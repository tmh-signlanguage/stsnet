"""SegBERT encoder, inference-only copy.

Vendored from the SegBERT repository (github.com/tmh-signlanguage/segbert, `segshubert/model/model.py` and
`segshubert/model/segmenter.py`). Only what a fine-tuned SegBERT phonology checkpoint needs at inference
time is kept: the per-stream lower encoders, segment pooling, the shared transformer, and boundary picking
from a frozen segmenter's lower features. Parameter names match the original, so state dicts load as is.

Each of the four streams (dominant hand, non-dominant hand, face, body) is encoded at frame rate, cut
into variable-length segments (boundaries at peaks of feature change in a frozen, previously trained
SegBERT's lower encoder), and mean-pooled to one token per segment. Tokens carry a stream embedding and a
continuous time encoding of their start/end, and a shared transformer attends over all streams' tokens.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, d, k=5, drop=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv1 = nn.Conv1d(d, 2 * d, k, padding=k // 2)
        self.conv2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):                       # x [B, T, d], pad [B, T] True = real
        h = self.norm(x).masked_fill(~pad[..., None], 0).transpose(1, 2)
        h = F.glu(self.conv1(h), dim=1)
        h = self.drop(self.conv2(h)).transpose(1, 2)
        return x + h


class LowerEncoder(nn.Module):
    """Frame-rate encoder for one stream. Input: features + a 'missing' flag + a 'masked' flag (always 0 here)."""

    def __init__(self, d_in, d, n_blocks=3, k=5, drop=0.1):
        super().__init__()
        self.inp = nn.Linear(d_in + 2, d)
        self.mask_emb = nn.Parameter(torch.zeros(d))   # used only in pre-training
        self.blocks = nn.ModuleList([ConvBlock(d, k, drop) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d)

    def forward(self, x, valid, pad):
        flags = torch.stack([valid.to(x.dtype), torch.zeros_like(valid, dtype=x.dtype)], -1)
        h = self.inp(torch.cat([x, flags], -1))
        for b in self.blocks:
            h = b(h, pad)
        return self.norm(h)


def fourier(t, n, max_period=60.0, min_period=0.04):
    periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n, device=t.device))
    a = 2 * math.pi * t[..., None] / periods
    return torch.cat([a.sin(), a.cos()], -1)


class TimeEncoding(nn.Module):
    def __init__(self, d, n=32):
        super().__init__()
        self.n = n
        self.mlp = nn.Sequential(nn.Linear(4 * n + 1, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, start, end):
        dur = (end - start).clamp(min=1e-3)
        f = torch.cat([fourier(start, self.n), fourier(end, self.n), dur.log()[..., None]], -1)
        return self.mlp(f)


def segment_pool(h, seg_id, n_seg):
    """Mean of frame features per segment. h [B, T, d], seg_id [B, T] (-1 pad) -> [B, S, d], tok_mask [B, S]."""
    B, T, d = h.shape
    S = int(n_seg.max())
    idx = seg_id.clamp(min=0)
    w = (seg_id >= 0).to(h.dtype)
    s = torch.zeros(B, S, d, device=h.device, dtype=h.dtype).scatter_add_(1, idx[..., None].expand(B, T, d),
                                                                         h * w[..., None])
    c = torch.zeros(B, S, device=h.device, dtype=h.dtype).scatter_add_(1, idx, w)
    tok_mask = torch.arange(S, device=h.device)[None] < n_seg[:, None]
    return s / c.clamp(min=1)[..., None], tok_mask


def segment_times(seg_id, n_seg, time, fps):
    """-> start, end [B, S] in seconds (end = last frame + 1/fps)."""
    B, T = seg_id.shape
    S = int(n_seg.max())
    idx = seg_id.clamp(min=0)
    big = torch.full((B, S), 1e9, device=time.device)
    start = big.scatter_reduce(1, idx, time.masked_fill(seg_id < 0, 1e9), "amin", include_self=True)
    end = torch.zeros(B, S, device=time.device).scatter_reduce(
        1, idx, time.masked_fill(seg_id < 0, -1e9), "amax", include_self=True) + 1.0 / fps
    tm = torch.arange(S, device=time.device)[None] < n_seg[:, None]
    return start.masked_fill(~tm, 0), end.masked_fill(~tm, 0)


class Block(nn.Module):
    def __init__(self, d, heads, ff=4, drop=0.1):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * d, d))
        self.heads = heads

    def forward(self, x, key_mask):                 # key_mask [B, N] True = real token
        B, N, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, d))
        return x + self.ff(self.n2(x))


class SegEncoder(nn.Module):
    def __init__(self, stream_dims, d_low=256, d=512, n_low=3, n_layers=8, heads=8, drop=0.1, fps=25.0):
        super().__init__()
        self.streams = list(stream_dims)
        self.fps = fps
        self.d = d
        self.lower = nn.ModuleDict({s: LowerEncoder(D, d_low, n_low, drop=drop) for s, D in stream_dims.items()})
        self.up = nn.ModuleDict({s: nn.Linear(d_low, d) for s in self.streams})
        self.stream_emb = nn.Parameter(torch.randn(len(self.streams), d) * 0.02)
        self.tok_mask_emb = nn.Parameter(torch.randn(len(self.streams), d) * 0.02)   # pre-training only
        self.time = TimeEncoding(d)
        self.blocks = nn.ModuleList([Block(d, heads, drop=drop) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def lower_features(self, batch):
        pad = batch["pad_mask"]
        return {s: self.lower[s](batch[s], batch[f"{s}_valid"] & pad, pad) for s in self.streams}

    def forward(self, batch, segs, low=None):
        """segs: {stream: (seg_id [B, T], n_seg [B])} -> dict(x [B, N, d], key_mask [B, N], spans {stream: (offset, S)})."""
        if low is None:
            low = self.lower_features(batch)
        toks, masks, spans, off = [], [], {}, 0
        for i, s in enumerate(self.streams):
            sid, n = segs[s]
            pooled, tm = segment_pool(low[s], sid, n)
            t = self.up[s](pooled)
            st, en = segment_times(sid, n, batch["time"], self.fps)
            t = t + self.time(st, en).to(t.dtype) + self.stream_emb[i].to(t.dtype)
            toks.append(t); masks.append(tm)
            spans[s] = (off, t.shape[1]); off += t.shape[1]
        x = torch.cat(toks, 1)
        key_mask = torch.cat(masks, 1)
        for b in self.blocks:
            x = b(x, key_mask)
        return dict(x=self.norm(x), key_mask=key_mask, spans=spans)


# ---------------------------------------------------------------- segmentation

def _smooth(x, k):
    if k <= 1:
        return x
    return F.avg_pool1d(x[:, None], k, stride=1, padding=k // 2, count_include_pad=False)[:, 0, :x.shape[1]]


def teacher_scores(feats, smooth=1):
    """feats [B, T, d] lower-encoder output -> [B, T] cosine dissimilarity to the previous frame."""
    f = F.normalize(feats.float(), dim=-1)
    d = 1 - (f[:, 1:] * f[:, :-1]).sum(-1)
    return _smooth(F.pad(d, (1, 0)), smooth)


@torch.no_grad()
def pick_boundaries(score, valid, pad_mask, rate, fps, min_len, max_len):
    """score [B, T] -> seg_id [B, T] (-1 on padding), n_seg [B]. Top round(rate * valid seconds) local maxima
    at least min_len frames apart; segments longer than max_len frames are split."""
    B, T = score.shape
    dev = score.device
    s = score.float().masked_fill(~(valid & pad_mask), float("-inf"))
    w = 2 * (min_len // 2) + 1 if min_len > 1 else 1
    if w > 1:
        mx = F.max_pool1d(s[:, None], w, stride=1, padding=w // 2)[:, 0]
        cand = (s == mx) & torch.isfinite(s)
    else:
        cand = torch.isfinite(s)
    cand[:, 0] = False
    sc = s.masked_fill(~cand, float("-inf"))
    k = (rate * valid.logical_and(pad_mask).sum(1).float() / fps).round().long().clamp(min=0)
    order = sc.argsort(dim=1, descending=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(T, device=dev).expand(B, T))
    bnd = cand & (ranks < k[:, None])
    bnd[:, 0] = True
    pos = torch.arange(T, device=dev).expand(B, T)
    start = torch.cummax(torch.where(bnd, pos, torch.zeros_like(pos)), dim=1).values
    bnd = bnd | (((pos - start) % max_len) == 0)
    sid = (bnd.long().cumsum(1) - 1).masked_fill(~pad_mask, -1)
    return sid, sid.max(1).values + 1
