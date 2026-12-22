"""
STS-Net demo — Gradio app for Hugging Face Spaces.

Upload a short sign-language video; the app extracts MediaPipe Holistic
pose, runs it through STS-Net v0.2 (`stsnet_v02_mas.pt`, the monotonic-
alignment checkpoint — ordered, temporally coherent per-frame predictions
rather than the flickering per-frame output of the attention-pooled
checkpoint), and shows the same per-frame activation heatmaps as
scripts/inspector.py, one collapsible pane per head, plus a MediaPipe
keypoint overlay on the video.

Deployed from the `demo/` directory of github.com/jbeskow/stsnet — see
demo/README.md for the exact file layout uploaded to the Space.

Runs on a free ZeroGPU Space: the model forward pass (the only real torch
compute — pose extraction is a CPU subprocess) is wrapped in `_run_model`,
decorated with `@spaces.GPU` so it gets a real GPU attached for that call.
`spaces.GPU` is a no-op outside the ZeroGPU runtime, so this also runs
unmodified on CPU (or a local GPU) for development.
"""

import base64
import html
import os
import subprocess
import tempfile
import shutil
from io import BytesIO
from pathlib import Path

import cv2
import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import spaces
import torch

from stsnet.clip_classifier import ClipClassifier
from stsnet.data.pose_io import load_pose_streams
from stsnet.segbert import SegBERTInference

import scripts.inspector as inspector
from scripts.inspector import (
    extract_pose,
    _model_activations,
    _load_raw_keypoints,
    HEAD_TITLES,
    HEAD_ORDER,
    N_SHOW,
)

# ---------------------------------------------------------------------------
# Model (loaded once at startup)
# ---------------------------------------------------------------------------

CKPT_PATH      = os.environ.get("STSNET_CKPT", "checkpoints/stsnet_v02_mas.pt")
MAX_DURATION_S = float(os.environ.get("STSNET_MAX_DURATION", 20))
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VIDEO_ELEM_ID  = "stsnet_video"
inspector.DEVICE = DEVICE   # _model_activations reads this module-level global


def _invert(d: dict) -> dict:
    return {v: k for k, v in d.items()}


def _load_segbert_entry(ckpt: Path) -> dict:
    print(f"Loading SegBERT phonology model from {ckpt}...")
    inf = SegBERTInference(ckpt, device=str(DEVICE))
    return {"name": ckpt.stem, "segbert": inf, "objective": "segbert", "no_z": True, "per_frame": "sigmoid"}


def _load_entry(ckpt: Path) -> dict:
    if torch.load(ckpt, map_location="cpu", weights_only=False).get("format") == "segbert_phonology_v1":
        return _load_segbert_entry(ckpt)
    print(f"Loading ClipClassifier from {ckpt}...")
    model, meta = ClipClassifier.from_checkpoint(str(ckpt), map_location=str(DEVICE))
    model.to(DEVICE)
    model.eval()
    n_dims    = meta.get("model_kwargs", {}).get("n_dims", 3)
    objective = meta.get("objective", "ap")
    # Objectives compose with "+" (e.g. "mpp_pretrain+mas_hard+pool"); any
    # MAS component means the per-frame heads were trained as softmax.
    mas = any(part.startswith("mas") for part in objective.split("+"))
    entry = {
        "name": ckpt.stem,
        "model": model,
        "no_z": n_dims == 2,
        "per_frame": "softmax" if mas else "sigmoid",
        "objective": objective,
        "vocab": {
            "idx_to_shape":  _invert(meta.get("shape_to_idx",  {})),
            "idx_to_att":    _invert(meta.get("att_to_idx",    {})),
            "idx_to_motion": _invert(meta.get("motion_to_idx", {})),
            "idx_to_cloc":   _invert(meta.get("cloc_to_idx",   {})),
            "idx_to_ctype":  _invert(meta.get("ctype_to_idx",  {})),
        },
    }
    print(f"  input: {'2D (xy only)' if entry['no_z'] else '3D (xyz)'}  "
          f"objective: {objective}  per-frame: {entry['per_frame']}")
    return entry


# Every checkpoint is loaded up front, not on demand: on ZeroGPU, moving a
# model to CUDA is only safe at import time (tensors get packed for the GPU
# worker then), and these are small (~17-27 MB each).
_default_ckpt = Path(CKPT_PATH)
_ckpts = sorted(_default_ckpt.parent.glob("*.pt"), key=lambda p: (p != _default_ckpt, p.name))
MODELS = {p.stem: _load_entry(p) for p in _ckpts}
DEFAULT_MODEL = _default_ckpt.stem


def _model_choice_label(name: str) -> str:
    e = MODELS[name]
    if "segbert" in e:
        return f"{name}  (SegBERT encoder, experimental, 2D)"
    return f"{name}  ({e['objective']}, {'2D' if e['no_z'] else '3D'})"

# ---------------------------------------------------------------------------
# Keypoint overlay drawing (same topology/colors as the inspector's JS)
# ---------------------------------------------------------------------------

_POSE_CONN = mp.solutions.pose.POSE_CONNECTIONS
_HAND_CONN = mp.solutions.hands.HAND_CONNECTIONS

# Matches scripts/inspector.py's drawKeypoints() stream colors (hex -> BGR).
_STREAM_STYLE = {
    "pose":       ((197, 209, 79),  _POSE_CONN, 3),
    "face":       ((96, 192, 240),  None,       1),
    "left_hand":  ((96, 69, 233),   _HAND_CONN, 2),
    "right_hand": ((255, 169, 90),  _HAND_CONN, 2),
}


def _draw_overlay(frame: np.ndarray, kp: dict, t: int) -> np.ndarray:
    for stream, (color, connections, radius) in _STREAM_STYLE.items():
        pts = kp[stream][t]
        if connections:
            for a, b in connections:
                pa, pb = pts[a], pts[b]
                if pa is not None and pb is not None:
                    cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                              color, 1, cv2.LINE_AA)
        for p in pts:
            if p is not None:
                cv2.circle(frame, (int(p[0]), int(p[1])), radius, color, -1, cv2.LINE_AA)
    return frame


def _build_overlay_video(src_video: Path, kp: dict, out_path: Path, progress=None) -> None:
    cap = cv2.VideoCapture(str(src_video))
    fps    = cap.get(cv2.CAP_PROP_FPS) or kp["fps"]
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or kp["width"]
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or kp["height"]
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or kp["T"]

    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE)
    try:
        t = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            kt = min(t + kp["frame_offset"], kp["T"] - 1)
            _draw_overlay(frame, kp, kt)
            proc.stdin.write(frame.tobytes())
            t += 1
            if progress is not None and n_frames:
                progress(min(1.0, t / n_frames))
    finally:
        cap.release()
        proc.stdin.close()
        stderr = proc.stderr.read()
        ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.decode(errors='replace')[-800:]}")


# ---------------------------------------------------------------------------
# Per-frame activation heatmaps — one collapsible pane per head, with a
# playhead line kept in sync with the shared <video> element client-side
# (no per-frame data round-trips to the server: it's purely a CSS left%
# derived from video.currentTime / video.duration).
# ---------------------------------------------------------------------------

def _pick_rows(probs: np.ndarray, n_show: int, pin_first: int | None) -> list[int]:
    C = probs.shape[1]
    max_act = probs.max(axis=0)
    others = [c for c in range(C) if c != pin_first]
    others.sort(key=lambda c: -max_act[c])
    rows = ([pin_first] if pin_first is not None else []) + others
    return rows[:n_show]


def _render_head_png(probs: np.ndarray, rows: list[int]) -> str:
    """Heatmap cells only — no axis, ticks or labels, and the Axes forced to
    fill the figure edge-to-edge (subplots_adjust to 0/1 margins). Row labels
    are rendered separately as an HTML sidebar (see _render_streams_html):
    baking variable-width label text into the image, as an earlier version
    did via ax.set_yticklabels + tight_layout, made the left margin (and so
    where x=0 actually falls in the image) depend on each head's longest
    label string — since different heads' label vocabularies have very
    different lengths, the playhead line (positioned as a plain left:X% of
    the image) was correct for some heads and visibly offset for others.
    An image that is always exactly the plot area, with no per-head-dependent
    margin, is what makes a single left:X% rule correct for every head.
    """
    fig, ax = plt.subplots(figsize=(10, max(1.0, len(rows) * 0.3)))
    ax.imshow(probs[:, rows].T, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1,
               interpolation="nearest")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# gr.HTML explicitly does not execute <script> tags embedded in its value
# (only static markup) — so none of this can be wired up per-render. Instead
# the CSS and all client-side behaviour live in the page <head> (via
# gr.Blocks(head=...), see HEAD_EXTRA below) and run once at page load:
#
#  - A persistent requestAnimationFrame loop drives the per-head playhead
#    lines AND a custom seek bar (native <input type="range"> — dragging it
#    is handled entirely by the browser, which tracks horizontal position
#    even once the pointer leaves the element, unlike Gradio's own video
#    scrubber). It re-queries the current video element, playhead divs and
#    seek bar fresh every frame rather than caching references, so it keeps
#    working across re-renders (new heatmaps after each Analyze run, a
#    possibly-recreated <video> node) with no reattachment logic needed.
#  - Left/Right arrow keys step the video by one frame (uses the clip's own
#    fps, embedded per-render in a hidden #stsnet-fps marker — see
#    _render_streams_html).
#  - A window-level dragover/drop preventDefault is a safety net against a
#    dropped file falling through to the browser's default "open as a new
#    page" behavior when it lands outside (or Gradio's own drop-zone isn't
#    live for) the video component.
# Each heatmap row gets a fixed pixel height, shared by its label and its
# image cells. Letting the image height follow its width (aspect ratio) made
# rows shorter than the label text on narrow (phone) screens, so the label
# column grew taller than the image and rows drifted out of alignment.
ROW_PX = 18
SEEK_THUMB = 14

HEAD_EXTRA = f"""
<style>
  .stsnet-head {{ border: 1px solid rgba(128,128,128,0.4); border-radius: 8px;
                  margin-bottom: 8px; overflow: hidden; }}
  .stsnet-head summary {{ cursor: pointer; padding: 8px 12px; font-weight: 600;
                           background: rgba(128,128,128,0.12); list-style: revert; }}
  .stsnet-panel {{ display: flex; align-items: stretch; }}
  .stsnet-labels {{ flex: 0 0 150px; display: flex; flex-direction: column; min-width: 0; }}
  .stsnet-labels span {{ flex: 1 1 0; min-height: 0; display: block; text-align: right;
                          font-size: 11px; line-height: {ROW_PX}px; padding-right: 6px;
                          white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  @media (max-width: 600px) {{ .stsnet-labels {{ flex-basis: 96px; }}
                               .stsnet-labels span {{ font-size: 10px; }} }}
  .stsnet-imgwrap {{ position: relative; flex: 1 1 auto; line-height: 0; min-width: 0; }}
  .stsnet-imgwrap img {{ width: 100%; height: 100%; display: block;
                          image-rendering: pixelated; }}
  .stsnet-playhead {{ position: absolute; top: 0; bottom: 0; left: 0; width: 2px;
                       transform: translateX(-1px); background: #e94560; pointer-events: none; }}
  /* The seek row mirrors a heatmap pane: a label-width time column, then a
     slider spanning exactly the heatmap image. The 1px side margins match
     the panes' borders. The slider's thumb is styled to a fixed width and
     the input overhangs by half of it on each side, so the thumb's centre
     sits on the image's first column at 0 and its last column at the end
     (a native range input stops the thumb's centre half a thumb short of
     each end, at a browser-dependent width). */
  .stsnet-seekrow {{ display: flex; align-items: center; margin: 4px 1px 10px; }}
  .stsnet-timecol {{ flex: 0 0 150px; box-sizing: border-box; padding-right: 6px;
                      text-align: right; font-family: ui-monospace, monospace;
                      font-variant-numeric: tabular-nums; white-space: nowrap; overflow: hidden; }}
  #stsnet-time {{ display: block; font-size: 12px; }}
  #stsnet-frame {{ display: block; font-size: 11px; opacity: 0.7; }}
  .stsnet-seekwrap {{ flex: 1 1 auto; min-width: 0; display: flex; }}
  #stsnet-seek {{ -webkit-appearance: none; appearance: none; background: transparent;
                   height: {SEEK_THUMB}px; margin: 0 -{SEEK_THUMB // 2}px;
                   width: calc(100% + {SEEK_THUMB}px); padding: 0; cursor: pointer; }}
  #stsnet-seek::-webkit-slider-runnable-track {{ height: 4px; border-radius: 2px;
                                                  background: rgba(128,128,128,0.4); }}
  #stsnet-seek::-webkit-slider-thumb {{ -webkit-appearance: none; width: {SEEK_THUMB}px;
                                         height: {SEEK_THUMB}px; border-radius: 50%; border: none;
                                         margin-top: -{(SEEK_THUMB - 4) // 2}px; background: #e94560; }}
  #stsnet-seek::-moz-range-track {{ height: 4px; border-radius: 2px; background: rgba(128,128,128,0.4); }}
  #stsnet-seek::-moz-range-thumb {{ width: {SEEK_THUMB}px; height: {SEEK_THUMB}px; border-radius: 50%;
                                     border: none; background: #e94560; }}
  @media (max-width: 600px) {{ .stsnet-timecol {{ flex-basis: 96px; }}
                               #stsnet-time {{ font-size: 10px; }} }}
  .stsnet-model {{ font-size: 13px; opacity: 0.75; margin-bottom: 6px; }}
</style>
<script>
(function() {{
  let scrubbing = false;

  function video() {{ return document.querySelector("#{VIDEO_ELEM_ID} video"); }}

  function ensureSeekBound() {{
    const seek = document.getElementById("stsnet-seek");
    if (seek && !seek.dataset.bound) {{
      seek.dataset.bound = "1";
      seek.addEventListener("pointerdown", function() {{ scrubbing = true; }});
      window.addEventListener("pointerup", function() {{ scrubbing = false; }});
      seek.addEventListener("input", function() {{
        const v = video();
        if (v && v.duration) v.currentTime = (seek.value / 1000) * v.duration;
      }});
    }}
    return seek;
  }}

  function tick() {{
    const v = video();
    const seek = ensureSeekBound();
    if (v && v.duration && !isNaN(v.duration)) {{
      const pct = Math.max(0, Math.min(1, v.currentTime / v.duration)) * 100;
      document.querySelectorAll(".stsnet-playhead").forEach(function(l) {{
        l.style.left = pct + "%";
      }});
      if (seek && !scrubbing) seek.value = pct * 10;
      const timeEl = document.getElementById("stsnet-time");
      if (timeEl) {{
        const txt = v.currentTime.toFixed(2) + " / " + v.duration.toFixed(2) + " s";
        if (timeEl.textContent !== txt) timeEl.textContent = txt;
      }}
      const frameEl = document.getElementById("stsnet-frame");
      const fpsEl = document.getElementById("stsnet-fps");
      const fps = fpsEl ? parseFloat(fpsEl.dataset.fps) : NaN;
      if (frameEl && isFinite(fps) && fps > 0) {{
        const ftxt = "frame " + Math.floor(v.currentTime * fps + 1e-3);
        if (frameEl.textContent !== ftxt) frameEl.textContent = ftxt;
      }}
    }}
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);

  document.addEventListener("keydown", function(e) {{
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const active = document.activeElement;
    if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA")) return;
    const v = video();
    if (!v) return;
    const fpsEl = document.getElementById("stsnet-fps");
    const fps = fpsEl ? parseFloat(fpsEl.dataset.fps) : 25;
    const step = (isFinite(fps) && fps > 0) ? (1 / fps) : 0.04;
    const dur = v.duration || Infinity;
    v.currentTime = Math.max(0, Math.min(dur,
      v.currentTime + (e.key === "ArrowRight" ? step : -step)));
    e.preventDefault();
  }});

  ["dragover", "drop"].forEach(function(ev) {{
    window.addEventListener(ev, function(e) {{ e.preventDefault(); }}, false);
  }});
}})();
</script>
"""


def _render_clip_summary(clip: dict, fps: float) -> str:
    a, b = clip["window"]
    items = "".join(
        f"<li><b>{html.escape(HEAD_TITLES.get(h, h))}:</b> {html.escape(lbl)} "
        f"<span style='opacity:0.6'>({p:.2f})</span></li>"
        for h, (lbl, p) in ((h, clip["top"][h]) for h in HEAD_ORDER if h in clip["top"])
    )
    return (f'<div class="stsnet-model">Clip-level prediction for the detected sign, frames {a}–{b} '
            f'({a / fps:.2f}–{b / fps:.2f} s):<ul style="margin:4px 0 8px 18px">{items}</ul>'
            f'The SegBERT model is trained clip-level; the heatmaps below are its prediction for a '
            f'~2 s window centred on each frame.</div>')


def _render_streams_html(model_out: dict, fps: float) -> str:
    present = [h for h in HEAD_ORDER if h in model_out["heads"]]
    sections = [
        f'<div class="stsnet-model">Model: <code>{html.escape(model_out["name"])}</code></div>'
        + (_render_clip_summary(model_out["clip"], fps) if model_out.get("clip") else "")
        + f'<div class="stsnet-seekrow">'
        f'<div class="stsnet-timecol"><span id="stsnet-time">0.00 s</span>'
        f'<span id="stsnet-frame">frame 0</span></div>'
        f'<div class="stsnet-seekwrap">'
        f'<input type="range" id="stsnet-seek" min="0" max="1000" value="0"></div></div>'
        f'<div id="stsnet-fps" data-fps="{fps}" style="display:none"></div>'
    ]
    for h in present:
        probs  = np.array(model_out["heads"][h]["probs"])
        labels = model_out["heads"][h]["labels"]
        pin    = 0 if h in ("motion", "cloc", "ctype") else None
        rows   = _pick_rows(probs, N_SHOW.get(h, 10), pin)
        img_uri = _render_head_png(probs, rows)
        label_spans = "".join(
            f'<span title="{html.escape(labels[r])}">{html.escape(labels[r])}</span>'
            for r in rows
        )
        open_attr = " open" if h == "shape" else ""
        sections.append(
            f'<details{open_attr} class="stsnet-head">'
            f'<summary>{HEAD_TITLES.get(h, h)}</summary>'
            f'<div class="stsnet-panel" style="height:{len(rows) * ROW_PX}px">'
            f'<div class="stsnet-labels">{label_spans}</div>'
            f'<div class="stsnet-imgwrap"><img src="{img_uri}" draggable="false">'
            f'<div class="stsnet-playhead"></div></div>'
            f'</div></details>'
        )
    return "".join(sections)


# ---------------------------------------------------------------------------
# ffprobe helpers
# ---------------------------------------------------------------------------

def _probe_duration(video_path: Path) -> float | None:
    result = None
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, timeout=10,
        )
        return float(result.stdout.decode().strip())
    except Exception as e:
        size = video_path.stat().st_size if video_path.exists() else None
        detail = (f"stdout={result.stdout[-300:]!r} stderr={result.stderr[-500:]!r}"
                  if result is not None else repr(e))
        print(f"ffprobe failed for {video_path} (size={size}): {detail}")
        return None


def _normalize_recording(src: Path) -> Path | None:
    """Browser MediaRecorder output (webm, or fragmented MP4 on iOS) is a
    streamed, variable-frame-rate file that often has no container duration
    and that OpenCV reads unreliably. Re-encode to a plain constant-rate
    H.264 MP4 (ffmpeg also applies any rotation metadata here)."""
    out = Path(tempfile.mkdtemp(prefix="stsnet_rec_")) / "webcam.mp4"
    cmd = [
        "ffmpeg", "-y", "-i", str(src), "-an",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-r", "30",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
        "-movflags", "+faststart", str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=120)
    if result.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        print(f"ffmpeg normalize failed for {src} (size={src.stat().st_size}): "
              f"{result.stderr.decode(errors='replace')[-800:]}")
        return None
    return out


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------

@spaces.GPU(duration=30)
def _run_model(model_name: str, streams3d: dict):
    return _model_activations(MODELS[model_name], streams3d)


@spaces.GPU(duration=60)
def _run_segbert(model_name: str, clip: dict):
    inf = MODELS[model_name]["segbert"]
    probs = inf.frame_probs(clip)
    cp = inf.clip_probs(clip)
    top = {h: (inf.labels[h].get(int(np.argmax(cp[h])), "?"), float(np.max(cp[h])))
           for h in inf.labels}
    return {
        "name": model_name,
        "per_frame": "sigmoid",
        "heads": {h: {"probs": p.round(4).tolist(),
                      "labels": [inf.labels[h].get(i, str(i)) for i in range(p.shape[1])]}
                  for h, p in probs.items()},
        "clip": {"window": cp["window"], "top": top},
    }


def run_demo(uploaded_path, show_overlay, left_dominant, model_name, prev_workdir,
             progress=gr.Progress()):
    if prev_workdir and os.path.isdir(prev_workdir):
        shutil.rmtree(prev_workdir, ignore_errors=True)

    if not uploaded_path:
        raise gr.Error("Please upload a video first.")
    video_path = Path(uploaded_path)

    progress(0.0, desc="Checking video...")
    duration = _probe_duration(video_path)
    if duration is None:
        raise gr.Error("Could not read this video file.")
    if duration > MAX_DURATION_S:
        raise gr.Error(
            f"This clip is {duration:.1f}s long; the demo is limited to "
            f"{MAX_DURATION_S:.0f}s so it stays responsive and within this "
            "free Space's daily GPU quota. Please trim it and try again."
        )

    workdir = Path(tempfile.mkdtemp(prefix="stsnet_demo_"))
    pose_path = workdir / "clip.pose"

    progress(0.05, desc="Extracting MediaPipe pose...")
    if not extract_pose(video_path, pose_path):
        raise gr.Error("Pose extraction failed for this video (no readable video stream?).")

    progress(0.5, desc="Loading pose streams...")
    streams3d = load_pose_streams(pose_path, "left" if left_dominant else "right",
                                  mirror_left=True)
    if streams3d is None:
        raise gr.Error("Could not load landmarks from this video — was a signer visible on camera?")

    progress(0.6, desc="Running STS-Net...")
    if model_name not in MODELS:
        model_name = DEFAULT_MODEL
    if "segbert" in MODELS[model_name]:
        clip = MODELS[model_name]["segbert"].load(pose_path, "left" if left_dominant else "right")
        if clip is None:
            raise gr.Error("Could not load landmarks from this video.")
        model_out = _run_segbert(model_name, clip)
    else:
        model_out = _run_model(model_name, streams3d)
    kp = _load_raw_keypoints(pose_path, video_path)

    progress(0.75, desc="Rendering activation heatmaps...")
    streams_html = _render_streams_html(model_out, kp["fps"])

    progress(0.8, desc="Rendering keypoint overlay...")
    overlay_path = workdir / "overlay.mp4"
    _build_overlay_video(video_path, kp, overlay_path,
                          progress=lambda f: progress(0.8 + 0.19 * f, desc="Rendering keypoint overlay..."))

    progress(1.0, desc="Done")
    display = str(overlay_path) if show_overlay else str(video_path)
    return display, streams_html, str(video_path), str(overlay_path), str(workdir)


def toggle_overlay(show_overlay, plain_path, overlay_path):
    if not plain_path:
        return gr.update()
    return overlay_path if show_overlay else plain_path


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

DESCRIPTION = """
# STS-Net — Swedish Sign Language phonology

Upload a short clip of someone signing and this model will predict eight
phonological properties (handshape, orientation, contact location/type,
motion direction, one-/two-handedness) frame by frame, and show how its
confidence evolves across the clip — expand a pane below to see a property's
per-frame activation heatmap, with a line tracking video playback.

Clips are capped at **{max_s:.0f} seconds** to keep this free Space
responsive. Pose is extracted with MediaPipe Holistic; nothing is stored
after your results are shown. See the
[GitHub repo](https://github.com/jbeskow/stsnet) for training code and model
details.
""".format(max_s=MAX_DURATION_S)

with gr.Blocks(title="STS-Net Demo", head=HEAD_EXTRA) as demo:
    gr.Markdown(DESCRIPTION)

    uploaded_state = gr.State()   # path of the most recently user-uploaded file
    plain_state    = gr.State()
    overlay_state  = gr.State()
    workdir_state  = gr.State()

    def _on_upload(path):
        name = f"### {Path(path).name}" if path else ""
        return path, name

    # Clips by signers held out from training (signer_2, signer_15).
    _example_labels = {
        "hok-03599-tecken.mp4":   "hök (hawk)",
        "apa-05890-tecken.mp4":   "apa (monkey)",
        "soffa-00669-tecken.mp4": "soffa (couch)",
    }
    _example_paths = [Path(__file__).parent / "examples" / n for n in _example_labels]

    clip_name_out = gr.Markdown()
    # Two columns side by side; Gradio wraps them into one stacked column
    # once the page is narrower than the two min_widths combined (phones).
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320):
            video = gr.Video(elem_id=VIDEO_ELEM_ID, sources=["upload", "webcam"],
                              label="Upload a sign-language clip, record one with your webcam, or drop one here")
        with gr.Column(scale=1, min_width=280):
            overlay_toggle = gr.Checkbox(value=True, label="Show MediaPipe keypoint overlay")
            left_toggle = gr.Checkbox(value=False, label="Mirror (dominant hand is left)")
            # Once `video` holds a result, dropping a replacement file onto it is
            # unreliable (Gradio's own drop-zone for Video doesn't consistently
            # stay live once the component has a value) — this button is a
            # guaranteed-to-work alternative for loading a different clip.
            new_clip_btn = gr.UploadButton("Load a different clip", file_types=["video"], size="sm")
            with gr.Accordion("Advanced", open=False):
                model_dd = gr.Dropdown(
                    choices=[(_model_choice_label(n), n) for n in MODELS],
                    value=DEFAULT_MODEL, label="Checkpoint",
                    info="Takes effect on the next Analyze.",
                )
            run_btn = gr.Button("Analyze", variant="primary")
            gr.Examples(
                examples=[[str(p)] for p in _example_paths],
                example_labels=[_example_labels[p.name] for p in _example_paths],
                inputs=[video], outputs=[uploaded_state, clip_name_out],
                fn=_on_upload, run_on_click=True,
                # On HF Spaces, cache_examples silently defaults to True whenever
                # fn + outputs are given, which disables run_on_click (and, here,
                # left uploaded_state empty — Analyze failed with "Please upload
                # a video first" even though the video preview loaded). Force it
                # off so clicking an example actually calls _on_upload live,
                # same as a real upload.
                cache_examples=False,
                label="Try an example clip",
            )

    streams_out = gr.HTML()

    video.upload(fn=_on_upload, inputs=video, outputs=[uploaded_state, clip_name_out])
    def _on_record(path):
        if not path:
            return None, ""
        fixed = _normalize_recording(Path(path))
        if fixed is None:
            raise gr.Error("Could not process this webcam recording — please try again, "
                           "or record with your camera app and upload the file.")
        return str(fixed), "### Webcam recording"

    # Webcam recordings never fire `upload` (that's reserved for the Upload
    # widget) — only `stop_recording`, once the recorded blob has been
    # saved server-side, so this is the equivalent hook for that path.
    video.stop_recording(fn=_on_record, inputs=video, outputs=[uploaded_state, clip_name_out])
    new_clip_btn.upload(fn=lambda p: (p,) + _on_upload(p),
                         inputs=new_clip_btn, outputs=[video, uploaded_state, clip_name_out])

    run_btn.click(
        fn=run_demo,
        inputs=[uploaded_state, overlay_toggle, left_toggle, model_dd, workdir_state],
        outputs=[video, streams_out, plain_state, overlay_state, workdir_state],
        concurrency_limit=1,
    )
    overlay_toggle.change(
        fn=toggle_overlay,
        inputs=[overlay_toggle, plain_state, overlay_state],
        outputs=[video],
    )

demo.queue(max_size=8)

if __name__ == "__main__":
    # ssr_mode defaults to an experimental on-by-default mode on recent
    # Gradio versions; disabled here after observing a first-load layout
    # oscillation that went away once the page's JS had fully hydrated
    # (e.g. after a manual window resize) — symptoms consistent with an
    # SSR/hydration mismatch. (Did not, on its own, fix drag-and-drop onto
    # an already-populated Video component — see new_clip_btn above.)
    demo.launch(ssr_mode=False)
