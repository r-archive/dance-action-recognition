"""Shared helpers for the dance classification project (NEW FILE).

p2 (dataset), p5 (evaluation) and p6 (demo) all import these functions,
so training and test data always go through exactly the same preprocessing.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "dataset"
RESULTS_DIR = ROOT / "results"

SEQ_LENGTH = 30      # frames per window (same as the baseline)
STRIDE = 15          # window step (same as the baseline)
VIS_THRESHOLD = 0.5  # MediaPipe visibility needed to count a joint as "seen"

# Full-body check: both ankles (27, 28) must be visible.
# The nose is NOT used: in nanigasuki the hands cover the face, which lowers the nose
# visibility even when the whole body is in the frame.
FULLBODY_JOINTS = [27, 28]

# MediaPipe Pose landmark groups
UPPER_JOINTS = list(range(0, 23))   # face, shoulders, arms, hands
LOWER_JOINTS = list(range(23, 33))  # hips, knees, ankles, feet

DISPLAY_NAMES = {
    "take_the_l": "Take the L",
    "nanigasuki": "Nanigasuki",
    "usagi": "Usagi",
}

DEFAULT_CONFIG = {
    "fps30": False,           # bring 60 fps videos down to 30 fps (same time scale for every window)
    "normalize": False,       # rotate/scale every segment into a body-centred frame
    "parts": "full",          # full | upper | lower
    "smooth": 0,              # 0 = off, otherwise moving-average window (3, 5, 9)
    "full_body_filter": True, # drop frames where the full body is not visible
    "seq_length": SEQ_LENGTH,
    "stride": STRIDE,
}


def load_npz(npz_path):
    """Read a p1 keypoint file.

    Returns
        frames: (T,) original video frame index of each detected frame
        pts:    (T, 33, 3) world coordinates
        vis:    (T, 33) visibility
    """
    data = np.load(npz_path, allow_pickle=True)["data"]
    empty = (np.zeros(0, int), np.zeros((0, 33, 3), np.float32), np.zeros((0, 33), np.float32))
    if len(data) == 0:
        return empty

    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"]).astype(float)
    frames, pts, vis = [], [], []
    for frame, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        if len(group) != 33:
            continue
        frames.append(int(frame))
        pts.append(group[["x", "y", "z"]].to_numpy(np.float32))
        vis.append(group["visibility"].to_numpy(np.float32))

    if not frames:
        return empty
    return np.asarray(frames), np.stack(pts), np.stack(vis)


def load_fps_table():
    """fps of every video, from data/keypoint_quality.csv (written by p1 --quality-only)."""
    import csv
    table = {}
    path = DATA_DIR / "keypoint_quality.csv"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    table[(row["label"], Path(row["file"]).stem)] = float(row["fps"])
                except (KeyError, ValueError):
                    pass
    return table


_FPS_TABLE = None


def load_sample(npz_path, cfg):
    """load_npz + optional resampling to 30 fps (NEW, experiment 3).

    A 30-frame window is 1.0 s at 30 fps but only 0.5 s at 60 fps, so the same dance
    looks twice as fast in 60 fps training videos. With cfg["fps30"], every 2nd frame
    of a 60 fps video is kept and frame numbers are divided by 2, so gaps stay gaps.
    """
    global _FPS_TABLE
    frames, pts, vis = load_npz(npz_path)
    if not cfg.get("fps30", False) or len(frames) == 0:
        return frames, pts, vis
    if _FPS_TABLE is None:
        _FPS_TABLE = load_fps_table()
    path = Path(npz_path)
    fps = _FPS_TABLE.get((path.parent.name, path.stem), 30.0)
    step = max(1, int(round(fps / 30.0)))
    if step == 1:
        return frames, pts, vis
    keep = frames % step == 0
    return frames[keep] // step, pts[keep], vis[keep]


def moving_average(seq, window):
    """Centered moving average along time with edge padding. seq: (T, 33, 3)."""
    if window <= 1 or len(seq) == 0:
        return seq
    pad = window // 2
    padded = np.pad(seq, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    out = np.empty_like(seq)
    for j in range(seq.shape[1]):
        for c in range(seq.shape[2]):
            out[:, j, c] = np.convolve(padded[:, j, c], kernel, mode="valid")
    return out


def body_frame_normalize(seq):
    """Express a segment in the dancer's own body frame (NEW, experiment 2).

    MediaPipe world coordinates are centred on the hips but their axes follow the CAMERA,
    so a different camera angle, a tilted phone or a different body size changes every
    number even when the dance is the same. Here, per segment:
      up    = mean direction hip-centre -> shoulder-centre
      right = mean direction left hip (23) -> right hip (24), made perpendicular to up
      fwd   = right x up
    and coordinates are divided by the median torso length (body-size normalisation).
    One rotation per segment (not per frame), so turning movements inside the dance remain.
    """
    if len(seq) == 0:
        return seq
    hip = (seq[:, 23] + seq[:, 24]) / 2
    sh = (seq[:, 11] + seq[:, 12]) / 2
    up = (sh - hip).mean(axis=0)
    up /= np.linalg.norm(up) + 1e-8
    right = (seq[:, 24] - seq[:, 23]).mean(axis=0)
    right -= up * np.dot(right, up)
    right /= np.linalg.norm(right) + 1e-8
    fwd = np.cross(right, up)
    R = np.stack([right, up, fwd])                 # rows = new axes
    out = (seq - hip[:, None, :]) @ R.T
    torso = np.median(np.linalg.norm(sh - hip, axis=1))
    return (out / (torso + 1e-8)).astype(np.float32)


def mask_parts(seq, parts):
    """Keep only the chosen body part; other joints are set to 0 (input size stays 99)."""
    if parts == "full":
        return seq
    keep = UPPER_JOINTS if parts == "upper" else LOWER_JOINTS
    out = np.zeros_like(seq)
    out[:, keep, :] = seq[:, keep, :]
    return out


def preprocess(frames, pts, vis, cfg):
    """Apply the preprocessing in `cfg`.

    Returns a list of continuous segments [(segment_frames, segment_pts), ...].
    Frames are split into segments wherever a frame is missing, so a window
    never jumps over a gap.
    """
    if len(frames) == 0:
        return []

    keep = np.ones(len(frames), dtype=bool)
    if cfg.get("full_body_filter", True):
        keep = vis[:, FULLBODY_JOINTS].min(axis=1) >= VIS_THRESHOLD
    frames, pts = frames[keep], pts[keep]
    if len(frames) == 0:
        return []

    breaks = np.where(np.diff(frames) != 1)[0] + 1
    segments = []
    for f_seg, p_seg in zip(np.split(frames, breaks), np.split(pts, breaks)):
        p_seg = moving_average(p_seg, int(cfg.get("smooth", 0)))
        if cfg.get("normalize", False):
            p_seg = body_frame_normalize(p_seg)
        p_seg = mask_parts(p_seg, cfg.get("parts", "full"))
        segments.append((f_seg, p_seg.astype(np.float32)))
    return segments


def make_windows(segments, seq_length=SEQ_LENGTH, stride=STRIDE):
    """Cut every segment into (seq_length, 99) windows.

    Returns X: (N, seq_length, 99) and end_frames: (N,) last video frame of each window.
    """
    X, ends = [], []
    for f_seg, p_seg in segments:
        for start in range(0, len(p_seg) - seq_length + 1, stride):
            X.append(p_seg[start:start + seq_length].reshape(seq_length, 99))
            ends.append(int(f_seg[start + seq_length - 1]))
    if not X:
        return np.zeros((0, seq_length, 99), np.float32), np.zeros(0, int)
    return np.asarray(X, np.float32), np.asarray(ends)


def recording_group(path):
    """Clips cut from one recording share a group: usagi_P1_front_01a/01b/01c -> usagi_P1_front_01."""
    stem = Path(path).stem
    return re.sub(r"(\d+)[a-z]$", r"\1", stem)


def angle_of(path):
    """front / 45 / youtube, read from the file name."""
    stem = Path(path).stem
    if stem.startswith("yt_"):
        return "youtube"
    if "_45_" in stem:
        return "45"
    if "_front_" in stem:
        return "front"
    return "unknown"


def load_config():
    path = DATASET_DIR / "config.json"
    if not path.exists():
        return dict(DEFAULT_CONFIG)
    with open(path, encoding="utf-8") as f:
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(json.load(f))
        return cfg


def load_labels():
    with open(DATASET_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}
    return labels, id_to_label
