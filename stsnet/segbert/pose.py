"""MediaPipe Holistic .pose -> SegBERT input streams.

Reproduces the SegBERT training input exactly (SegBERT `segshubert/eval/wlasl.to_stored` +
`segshubert/data/dataset.assemble_stsnet`, STS-Net keypoint layout, 2D):

  dom_hand / nondom_hand  21 points, wrist-centred, / shoulder width            [T, 42]
  face                    the 25 STS-Net face points, rel. to the median shoulder midpoint, / shoulder width   [T, 50]
  body                    MediaPipe pose 11..22, same frame                       [T, 24]

The shoulder midpoint and width are per-clip medians over frames where both shoulders are tracked. A
left-dominant signer is mirrored (x negated everywhere, the left hand becomes the dominant hand). Missing
points are zero, with a per-stream validity mask. SegBERT runs at 25 fps; other frame rates are resampled
(nearest frame).
"""
from pathlib import Path

import numpy as np
import torch

from stsnet.data.pose_io import (_FACE_INDICES, _LEFT_HAND_SLICE, _RIGHT_HAND_SLICE, _UPPER_BODY_INDICES,
                                 masked_to_float)

FPS = 25.0
STREAMS = ("dom_hand", "nondom_hand", "face", "body")
_FACE_VALID = 17         # index of face-mesh point 0 (upper lip) among the 25 face points: face-visible flag
_L_SH, _R_SH, _L_WR, _R_WR = 0, 1, 4, 5    # in the 12-point body (MediaPipe 11, 12, 15, 16)


def read_pose(pose_path) -> tuple[dict, float] | None:
    """-> ({left_hand [T,21,3], right_hand, body [T,12,3], face [T,25,3]} with NaN for missing, fps)."""
    from pose_format import Pose
    try:
        with open(pose_path, "rb") as f:
            pose = Pose.read(f.read())
    except Exception:
        return None
    fps = float(pose.body.fps or FPS)
    pose.normalize()
    data = pose.body.data[:, 0, :, :]
    conf = pose.body.confidence[:, 0, :]
    raw = dict(left_hand=masked_to_float(data[:, _LEFT_HAND_SLICE], conf[:, _LEFT_HAND_SLICE]),
               right_hand=masked_to_float(data[:, _RIGHT_HAND_SLICE], conf[:, _RIGHT_HAND_SLICE]),
               body=masked_to_float(data[:, _UPPER_BODY_INDICES], conf[:, _UPPER_BODY_INDICES]),
               face=masked_to_float(data[:, _FACE_INDICES], conf[:, _FACE_INDICES]))
    return raw, fps


def resample_index(T: int, fps: float, target: float = FPS) -> np.ndarray:
    """Frame indices (into the original T frames) of a nearest-frame resampling from fps to target."""
    if abs(fps - target) < 0.5:
        return np.arange(T)
    n = max(1, int(round(T * target / fps)))
    return np.minimum(np.round(np.arange(n) * fps / target).astype(int), T - 1)


def hand_ratio(raw: dict) -> float:
    """Right-hand share of raised-wrist motion energy (SegBERT build_shards.seg_stats); < 0.45 = left-dominant."""
    body = raw["body"]
    ok = lambda a: ~np.isnan(a[..., 0])
    sh = ok(body[:, _L_SH]) & ok(body[:, _R_SH])
    d = np.nan_to_num(body[..., :2])
    sw = np.linalg.norm(d[:, _L_SH] - d[:, _R_SH], axis=-1)
    swm = float(np.median(sw[sh])) if sh.any() else float("nan")
    mid = (d[:, _L_SH] + d[:, _R_SH]) / 2

    def energy(wr, present):
        if not (swm > 0):
            return 0.0
        x = (d[:, wr] - mid) / swm
        up = (x[:, 1] < 0.8) & sh & present
        v = np.linalg.norm(np.diff(x, axis=0), axis=-1)
        return float(np.where(up[1:] & up[:-1], np.clip(v, 0, 0.5), 0.0).sum())
    el = energy(_L_WR, ok(body[:, _L_WR]) | ok(raw["left_hand"][:, 0]))
    er = energy(_R_WR, ok(body[:, _R_WR]) | ok(raw["right_hand"][:, 0]))
    return er / (el + er) if el + er > 0 else 0.5


def assemble(raw: dict, mirror: bool, n_coords: int = 2) -> tuple[dict, dict]:
    """raw arrays (NaN = missing) -> (streams {name: [T, D] float32}, valid {name: [T] bool})."""
    c = n_coords
    lh, rh, body, face = (np.asarray(raw[k], np.float32) for k in ("left_hand", "right_hand", "body", "face"))
    conf = {k: ~np.isnan(v[..., 0]) for k, v in dict(lh=lh, rh=rh, body=body, face=face).items()}
    lh, rh, body, face = (np.nan_to_num(v) for v in (lh, rh, body, face))
    T = body.shape[0]
    sh_ok = conf["body"][:, _L_SH] & conf["body"][:, _R_SH]
    mid = (body[:, _L_SH] + body[:, _R_SH]) / 2
    sw = np.linalg.norm(body[:, _L_SH, :2] - body[:, _R_SH, :2], axis=-1)
    center = np.median(mid[sh_ok], axis=0) if sh_ok.any() else np.full(3, np.nan, np.float32)
    scale = float(np.median(sw[sh_ok])) if sh_ok.any() else float("nan")
    if not np.isfinite(scale) or scale <= 1e-4:      # no shoulders: mean of all tracked points, nominal scale
        pts = [a[m] for a, m in ((lh, conf["lh"]), (rh, conf["rh"]), (body, conf["body"]), (face, conf["face"]))]
        allp = np.concatenate([p.reshape(-1, 3) for p in pts], 0)
        center = allp.mean(0) if len(allp) else np.zeros(3, np.float32)
        scale = 0.25
    sx = -1.0 if mirror else 1.0
    (dh, dv), (nh, nv) = ((lh, conf["lh"]), (rh, conf["rh"])) if mirror else ((rh, conf["rh"]), (lh, conf["lh"]))

    def hand(h, present):
        v = present[:, 0]
        h = (h - h[:, :1]) / scale
        h[..., 0] *= sx
        h[~v] = 0
        return h[..., :c].reshape(T, -1), v

    dom, dval = hand(dh, dv)
    nd, nval = hand(nh, nv)
    rel = lambda a: ((a - center) / scale) * np.array([sx, 1.0, 1.0], np.float32)
    fv = conf["face"][:, _FACE_VALID]
    f = rel(face)
    f[~fv] = 0
    b = rel(body)
    b[~conf["body"]] = 0
    streams = dict(dom_hand=dom, nondom_hand=nd, face=f[..., :c].reshape(T, -1), body=b[..., :c].reshape(T, -1))
    valid = dict(dom_hand=dval, nondom_hand=nval, face=fv, body=sh_ok)
    return ({k: np.ascontiguousarray(v, dtype=np.float32) for k, v in streams.items()}, valid)


def active_span(raw: dict, mirror: bool, margin: int = 2) -> tuple[int, int]:
    """Frames where a hand is raised (wrist above the shoulder line + 1.2 shoulder widths): trims the rest
    pose before and after an isolated sign. Falls back to the whole clip."""
    body = raw["body"]
    T = body.shape[0]
    sh = ~np.isnan(body[:, _L_SH, 0]) & ~np.isnan(body[:, _R_SH, 0])
    if not sh.any():
        return 0, T
    sy = np.median((body[sh, _L_SH, 1] + body[sh, _R_SH, 1]) / 2)
    sw = np.median(np.abs(body[sh, _L_SH, 0] - body[sh, _R_SH, 0]))
    act = np.zeros(T, bool)
    for h in (raw["left_hand"], raw["right_hand"]):
        ok = ~np.isnan(h[:, 0, 0])
        act |= ok & (np.nan_to_num(h[:, 0, 1]) < sy + 1.2 * sw)
    idx = np.nonzero(act)[0]
    if len(idx) < 4:
        return 0, T
    return max(int(idx[0]) - margin, 0), min(int(idx[-1]) + 1 + margin, T)


def to_batch(samples: list[tuple[dict, dict]], device, fps: float = FPS) -> dict:
    """[(streams, valid)] -> padded model batch (pad_mask True = real frame)."""
    B = len(samples)
    T = max(s[0]["body"].shape[0] for s in samples)
    out = {}
    for k in STREAMS:
        D = samples[0][0][k].shape[1]
        x = torch.zeros(B, T, D)
        v = torch.zeros(B, T, dtype=torch.bool)
        for i, (st, va) in enumerate(samples):
            n = st[k].shape[0]
            x[i, :n] = torch.from_numpy(st[k])
            v[i, :n] = torch.from_numpy(np.asarray(va[k], bool))
        out[k], out[f"{k}_valid"] = x.to(device), v.to(device)
    lengths = torch.tensor([s[0]["body"].shape[0] for s in samples])
    out["pad_mask"] = (torch.arange(T)[None] < lengths[:, None]).to(device)
    out["time"] = (torch.arange(T, dtype=torch.float32) / fps)[None].expand(B, T).contiguous().to(device)
    out["lengths"] = lengths.to(device)
    return out
