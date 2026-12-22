"""SegBERT phonology model: a fine-tuned SegBERT encoder with STS-Net's phonology heads.

Clip-level: the encoder's final-layer tokens are averaged per stream, the four stream means concatenated
(4 x 512 = 2048-d) and passed through BatchNorm -> Linear 512 -> GELU -> one linear head per property
(multi-hot, sigmoid) plus a 2-way hand-type head.
"""
import torch
import torch.nn as nn

from .encoder import LowerEncoder, SegEncoder, pick_boundaries, teacher_scores

HEADS = ("shape", "att", "nondom_shape", "nondom_att", "cloc", "ctype", "motion")


class PhonologyHead(nn.Module):
    def __init__(self, d, sizes, h=512, p=0.2):
        super().__init__()
        self.trunk = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(p))
        self.heads = nn.ModuleDict({k: nn.Linear(h, n) for k, n in sizes.items()})
        self.ht = nn.Linear(h, 2)

    def forward(self, x):
        z = self.trunk(x)
        out = {k: m(z) for k, m in self.heads.items()}
        out["hand_type"] = self.ht(z)
        return out


class SegBERTPhonology(nn.Module):
    def __init__(self, stream_dims, model_cfg, seg_cfg, head_sizes, head_hidden=512, segmenter_low_cfg=None,
                 fps=25.0):
        super().__init__()
        m = model_cfg
        self.encoder = SegEncoder(stream_dims, d_low=m["d_low"], d=m["d"], n_low=m["n_low"],
                                  n_layers=m["n_layers"], heads=m["heads"], fps=fps)
        self.streams = list(stream_dims)
        self.seg_cfg = seg_cfg
        self.fps = fps
        sl = segmenter_low_cfg or dict(d_low=m["d_low"], n_low=m["n_low"])
        # frozen lower encoders of an earlier SegBERT run: their feature changes place the segment boundaries
        self.segmenter = nn.ModuleDict({s: LowerEncoder(D, sl["d_low"], sl["n_low"]) for s, D in stream_dims.items()})
        self.head = PhonologyHead(m["d"] * len(self.streams), head_sizes, head_hidden)

    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        if ck.get("format") != "segbert_phonology_v1":
            raise ValueError(f"{path} is not a SegBERT phonology checkpoint")
        model = cls(ck["stream_dims"], ck["model_cfg"], ck["seg_cfg"], ck["head_sizes"], ck.get("head_hidden", 512),
                    ck.get("segmenter_low_cfg"), ck.get("fps", 25.0))
        model.encoder.load_state_dict({k: v.float() for k, v in ck["encoder"].items()})
        model.segmenter.load_state_dict({k: v.float() for k, v in ck["segmenter"].items()})
        model.head.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["head"].items()})
        model.eval()
        return model, ck

    @torch.no_grad()
    def segment(self, batch):
        sc = self.seg_cfg
        pad = batch["pad_mask"]
        segs = {}
        for s in self.streams:
            low = self.segmenter[s](batch[s], batch[f"{s}_valid"] & pad, pad)
            segs[s] = pick_boundaries(teacher_scores(low), batch[f"{s}_valid"], pad, sc["rate"][s], self.fps,
                                      sc["min_len"][s], sc["max_len"])
        return segs

    def encode(self, batch):
        segs = self.segment(batch)
        return self.encoder(batch, segs), segs

    @staticmethod
    def pool(out, streams):
        """Mean of each stream's tokens, concatenated -> [B, 4 * d]."""
        feats = []
        for s in streams:
            o, S = out["spans"][s]
            m = out["key_mask"][:, o:o + S, None].to(out["x"].dtype)
            feats.append((out["x"][:, o:o + S] * m).sum(1) / m.sum(1).clamp(min=1))
        return torch.cat(feats, -1)

    def forward(self, batch):
        out, segs = self.encode(batch)
        emb = self.pool(out, self.streams)
        logits = self.head(emb)
        return dict(logits=logits, clip_emb=emb, tokens=out, segs=segs)

    @staticmethod
    def frame_tokens(out, segs, streams):
        """Each frame gets its segment's token, per stream, concatenated -> [B, T, 4 * d]."""
        fs = []
        for s in streams:
            o, S = out["spans"][s]
            tok = out["x"][:, o:o + S]
            sid, _ = segs[s]
            g = tok.gather(1, sid.clamp(min=0)[..., None].expand(-1, -1, tok.shape[-1]))
            fs.append(g.masked_fill((sid < 0)[..., None], 0))
        return torch.cat(fs, -1)
