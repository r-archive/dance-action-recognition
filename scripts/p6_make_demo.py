"""p6: make the demo video with predictions drawn on the test videos (NEW FILE).

For every frame, the label shown is the prediction of the most recent 30-frame window
(sliding-window display), so viewers can see WHEN the model is right or wrong.
  green box = prediction matches the true dance, red box = wrong
  bars      = probability of each class (confidence)
  bottom    = whole-video result (average of all windows, same rule as p5)

The demo is written OUTSIDE the GitHub folder rules: demo/ is in .gitignore.
Upload the MP4 to E-class only.

Usage
  python scripts\\p6_make_demo.py                       # all test videos
  python scripts\\p6_make_demo.py --max-seconds 8       # use at most 8 s per clip (keeps it 1-3 min)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.dance_utils import (DATA_DIR, DISPLAY_NAMES, load_config, load_labels,  # noqa: E402
                               load_npz, load_sample, make_windows, preprocess)
from p3_train_mlp import ActionMLP  # noqa: E402

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
W, H, FPS = 720, 1280, 30
GREEN, RED, WHITE, GRAY = (60, 180, 75), (40, 40, 220), (255, 255, 255), (150, 150, 150)


def fit(frame):
    """Letterbox any frame into a W x H canvas."""
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    resized = cv2.resize(frame, (int(w * s), int(h * s)))
    canvas = np.zeros((H, W, 3), np.uint8)
    y0, x0 = (H - resized.shape[0]) // 2, (W - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


def text(img, s, org, scale=1.0, color=WHITE, thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def title_card(class_names, seconds=3):
    img = np.full((H, W, 3), 30, np.uint8)
    text(img, "Dance classification demo", (60, 420), 1.3)
    text(img, "Classes:", (60, 540), 1.1, GRAY)
    for i, name in enumerate(class_names):
        text(img, f"- {name}", (90, 620 + i * 70), 1.2)
    text(img, "Test videos (not used for training)", (60, 900), 0.9, GRAY)
    return [img] * (FPS * seconds)


def draw_overlay(img, true_name, probs, names, video_pred, video_conf):
    if probs is None:
        cv2.rectangle(img, (0, 0), (W, 150), (40, 40, 40), -1)
        text(img, f"TRUE: {true_name}", (20, 50), 1.0)
        text(img, "PRED: waiting for 30 frames / full body", (20, 110), 0.8, GRAY)
    else:
        pred = int(np.argmax(probs))
        ok = names[pred] == true_name
        color = GREEN if ok else RED
        cv2.rectangle(img, (0, 0), (W, 150), color, -1)
        text(img, f"TRUE: {true_name}", (20, 50), 1.0)
        text(img, f"PRED: {names[pred]}  {probs[pred]:.0%}  {'OK' if ok else 'WRONG'}", (20, 115), 1.1)
        for i, (n, p) in enumerate(zip(names, probs)):
            y = 180 + i * 40
            cv2.rectangle(img, (20, y), (20 + int(300 * p), y + 26), color if i == pred else GRAY, -1)
            text(img, f"{n} {p:.0%}", (330, y + 22), 0.7)
    vcolor = GREEN if video_pred == true_name else RED
    cv2.rectangle(img, (0, H - 80), (W, H), vcolor, -1)
    text(img, f"Whole video: {video_pred} {video_conf:.0%}", (20, H - 28), 0.95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seconds", type=float, default=0, help="limit per clip, 0 = whole clip")
    parser.add_argument("--out", default=str(ROOT / "demo" / "demo.mp4"))
    args = parser.parse_args()

    cfg = load_config()
    labels, id_to_label = load_labels()
    names = [DISPLAY_NAMES.get(id_to_label[i], id_to_label[i]) for i in range(len(labels))]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionMLP(input_size=cfg["seq_length"] * 99, num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        sys.exit("Could not open the video writer.")

    frames_written, wrong_windows, wrong_videos = 0, 0, []
    for f in title_card(names):
        writer.write(f)
        frames_written += 1

    for class_name in labels:
        for video in sorted((DATA_DIR / "test_videos" / class_name).glob("*.mp4")):
            npz = DATA_DIR / "test_keypoints" / class_name / f"{video.stem}.npz"
            if not npz.exists():
                print(f"  skip {video.name}: run p1 first")
                continue
            X, ends = make_windows(preprocess(*load_sample(npz, cfg), cfg))
            true_name = DISPLAY_NAMES.get(class_name, class_name)
            if len(X) == 0:
                print(f"  skip {video.name}: no full-body window")
                continue
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(X).to(device)), dim=1).cpu().numpy()
            avg = probs.mean(axis=0)
            video_pred = names[int(avg.argmax())]
            wrong_windows += int((probs.argmax(axis=1) != labels[class_name]).sum())
            if video_pred != true_name:
                wrong_videos.append(video.name)

            cap = cv2.VideoCapture(str(video))
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok or (args.max_seconds and idx >= args.max_seconds * FPS):
                    break
                # latest window that ended at or before this frame (and not too long ago)
                k = np.searchsorted(ends, idx, side="right") - 1
                p = probs[k] if k >= 0 and idx - ends[k] <= 15 else None
                img = fit(frame)
                draw_overlay(img, true_name, p, names, video_pred, float(avg.max()))
                text(img, video.stem, (20, H - 100), 0.6, GRAY, 1)
                writer.write(img)
                frames_written += 1
                idx += 1
            cap.release()
            print(f"  added {video.name}: whole-video prediction = {video_pred}")

    writer.release()
    seconds = frames_written / FPS
    print(f"\nSaved demo: {out}  ({seconds:.0f} s)")
    if seconds > 180:
        print("  -> too long (max 3 min): rerun with e.g. --max-seconds 8")
    elif seconds < 60:
        print("  -> too short (min 1 min): add more test clips or remove --max-seconds")
    print(f"Wrong windows (red moments): {wrong_windows}")
    print(f"Wrong videos: {wrong_videos if wrong_videos else 'none'}")
    if wrong_windows == 0:
        print("  -> the demo needs at least one failure scene: add a harder test clip (e.g. 45 degrees).")


if __name__ == "__main__":
    main()
