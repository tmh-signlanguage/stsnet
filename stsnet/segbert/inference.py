"""Inference API for the SegBERT-based phonology model (same interface as ClipClassifierInference)."""
from pathlib import Path

import numpy as np
import torch

from .model import HEADS, SegBERTPhonology
from .pose import FPS, active_span, assemble, hand_ratio, read_pose, resample_index, to_batch

ALL_HEADS = HEADS + ("hand_type",)


def is_segbert_checkpoint(path) -> bool:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return isinstance(ck, dict) and ck.get("format") == "segbert_phonology_v1"


class SegBERTInference:
    """
    Phonological property prediction with a fine-tuned SegBERT encoder.

    The model is clip-level: it was trained on isolated signs cut to the sign window +-4 frames (25 fps),
    so `predict_phonology` crops the clip the same way. Give `sign_start` / `sign_end` (frames of the input
    file) when known; otherwise the sign is located as the frames where a hand is raised above rest.

    Args:
        checkpoint_path: a `segbert_phonology_v1` checkpoint (e.g. checkpoints/stsnet_segbert.pt).
        device:          torch device string.
    """

    def __init__(self, checkpoint_path, device: str = "cpu"):
        self.device = torch.device(device)
        self.model, ck = SegBERTPhonology.from_checkpoint(str(checkpoint_path), map_location="cpu")
        self.model.to(self.device).eval()
        self.margin = int(ck.get("margin", 4))
        self.max_frames = int(ck.get("max_frames", 250))
        self.n_coords = int(ck.get("data_cfg", {}).get("n_coords", 2))
        self.vocab_meta = ck["vocab"]
        inv = lambda d: {v: k for k, v in d.items()}
        v = ck["vocab"]
        self.labels = {"shape": inv(v["shape_to_idx"]), "att": inv(v["att_to_idx"]),
                       "nondom_shape": inv(v["shape_to_idx"]), "nondom_att": inv(v["att_to_idx"]),
                       "cloc": inv(v["cloc_to_idx"]), "ctype": inv(v["ctype_to_idx"]),
                       "motion": inv(v["motion_to_idx"]), "hand_type": {0: "one", 1: "two"}}
        self.result = ck.get("result")

    # ------------------------------------------------------------------ input
    def load(self, pose_path, handedness: str = "right"):
        """-> dict(raw, idx, mirror, fps): raw arrays resampled to 25 fps, idx = original frame of each."""
        r = read_pose(Path(pose_path))
        if r is None:
            return None
        raw, fps = r
        return self.from_raw(raw, fps, handedness)

    def from_raw(self, raw: dict, fps: float, handedness: str = "right"):
        """Same as load(), from arrays already in memory (left_hand, right_hand, body, face; NaN = missing)."""
        T_in = raw["body"].shape[0]
        idx = resample_index(T_in, fps)
        raw = {k: np.asarray(v, np.float32)[idx] for k, v in raw.items()}
        mirror = hand_ratio(raw) < 0.45 if handedness == "auto" else handedness == "left"
        return dict(raw=raw, idx=idx, mirror=mirror, fps=fps, T_in=T_in)

    def _to25(self, clip, f):
        return int(np.searchsorted(clip["idx"], f))

    def sign_window(self, clip, sign_start=None, sign_end=None):
        """-> (a, b) in 25-fps frames: the sign window +- margin, at most max_frames (centred)."""
        T = clip["raw"]["body"].shape[0]
        if sign_start is not None and sign_end is not None:
            a, b = self._to25(clip, sign_start), self._to25(clip, sign_end)
        else:
            a, b = active_span(clip["raw"], clip["mirror"], margin=0)
        a, b = max(a - self.margin, 0), min(b + self.margin, T)
        if b - a < 4:
            a, b = 0, T
        if b - a > self.max_frames:
            o = a + (b - a - self.max_frames) // 2
            a, b = o, o + self.max_frames
        return a, b

    def _sample(self, clip, a, b):
        return assemble({k: v[a:b] for k, v in clip["raw"].items()}, clip["mirror"], self.n_coords)

    # ------------------------------------------------------------------ clip level
    @torch.no_grad()
    def clip_probs(self, clip, sign_start=None, sign_end=None) -> dict:
        """-> {head: probability vector} (sigmoid for multi-hot heads, softmax for hand type), plus 'window'."""
        a, b = self.sign_window(clip, sign_start, sign_end)
        out = self.model(to_batch([self._sample(clip, a, b)], self.device))
        res = {h: torch.sigmoid(out["logits"][h][0]).cpu().numpy() for h in HEADS}
        res["hand_type"] = torch.softmax(out["logits"]["hand_type"][0], -1).cpu().numpy()
        res["window"] = (int(clip["idx"][a]), int(clip["idx"][b - 1]) + 1)
        res["clip_emb"] = out["clip_emb"][0].cpu().numpy()
        return res

    def predict_phonology(self, pose_path, sign_start=None, sign_end=None, handedness="right") -> dict | None:
        """Top-1 label per property for one sign: {shape, att, cloc, ctype, motion, hand_type, nondom_shape, nondom_att}."""
        clip = self.load(pose_path, handedness)
        if clip is None:
            return None
        p = self.clip_probs(clip, sign_start, sign_end)
        return {h: self.labels[h].get(int(np.argmax(p[h])), str(int(np.argmax(p[h])))) for h in ALL_HEADS}

    def embed_clip(self, pose_path, sign_start=None, sign_end=None, handedness="right") -> np.ndarray | None:
        """2048-d clip embedding (per-stream token means of the fine-tuned encoder)."""
        clip = self.load(pose_path, handedness)
        if clip is None:
            return None
        return self.clip_probs(clip, sign_start, sign_end)["clip_emb"]

    # ------------------------------------------------------------------ frame level
    @torch.no_grad()
    def frame_probs(self, clip, win: int = 56, stride: int = 2, batch: int = 64) -> dict:
        """Per-frame probabilities from a sliding clip-level window.

        The model is clip-level, so per-frame output is the clip prediction for a `win`-frame window
        (25 fps; 56 = a typical sign window + margins) centred on each frame, computed every `stride`
        frames and held in between. Returned at the input file's frame rate: {head: [T_in, C]}.
        """
        T = clip["raw"]["body"].shape[0]
        centres = np.arange(0, T, stride)
        spans = [(max(0, c - win // 2), min(T, max(0, c - win // 2) + win)) for c in centres]
        spans = [(max(0, b - win), b) if b - a < win else (a, b) for a, b in spans]
        probs = {h: [] for h in ALL_HEADS}
        for i in range(0, len(spans), batch):
            out = self.model(to_batch([self._sample(clip, a, b) for a, b in spans[i:i + batch]], self.device))
            for h in HEADS:
                probs[h].append(torch.sigmoid(out["logits"][h]).cpu().numpy())
            probs["hand_type"].append(torch.softmax(out["logits"]["hand_type"], -1).cpu().numpy())
        probs = {h: np.concatenate(v) for h, v in probs.items()}
        # 25-fps frame t -> its window; then back to the input frame rate
        at = np.minimum(np.arange(T) // stride, len(centres) - 1)
        T_in = clip["T_in"]
        back = np.minimum(np.searchsorted(clip["idx"], np.arange(T_in)), T - 1)
        return {h: p[at][back] for h, p in probs.items()}

    def predict_frames(self, pose_path, handedness="right") -> dict | None:
        """Per-frame top-1 labels (one entry per input frame) from frame_probs."""
        clip = self.load(pose_path, handedness)
        if clip is None:
            return None
        p = self.frame_probs(clip)
        return {h: [self.labels[h].get(int(i), str(int(i))) for i in p[h].argmax(1)] for h in ALL_HEADS}

    @torch.no_grad()
    def frame_features(self, pose_path, handedness="right") -> np.ndarray | None:
        """Per-frame encoder features [T_in, 2048]: each frame gets its segment's final-layer token, per
        stream (whole clip in one pass, at most max_frames x 4 frames recommended)."""
        clip = self.load(pose_path, handedness)
        if clip is None:
            return None
        T = clip["raw"]["body"].shape[0]
        out = self.model(to_batch([self._sample(clip, 0, T)], self.device))
        f = self.model.frame_tokens(out["tokens"], out["segs"], self.model.streams)[0].cpu().numpy()
        back = np.minimum(np.searchsorted(clip["idx"], np.arange(clip["T_in"])), T - 1)
        return f[back]
