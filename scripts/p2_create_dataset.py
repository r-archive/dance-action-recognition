"""p2: build train / validation windows (MODIFIED from the baseline).

Changes from the baseline p2
  - split by RECORDING GROUP, not by random file: clips cut from one recording
    (e.g. usagi_P1_front_01a/01b/01c) always go to the same side -> no leakage
  - frames where the full body is not visible are dropped (--no-filter turns this off)
  - windows never jump over missing frames
  - options for the experiments: --parts full|upper|lower, --smooth 0|3|5|9
  - saves config.json (so p5/p6 apply the same preprocessing to test videos)
    and split.json (which files went to train / val, for the report)

Usage
  python scripts\\p2_create_dataset.py                      # baseline-like setting
  python scripts\\p2_create_dataset.py --parts upper        # experiment: upper body only
  python scripts\\p2_create_dataset.py --smooth 5           # experiment: 5-frame moving average
  python scripts\\p2_create_dataset.py --normalize          # experiment: body-frame normalisation
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.dance_utils import (DATA_DIR, DATASET_DIR, DEFAULT_CONFIG, load_npz, load_sample,  # noqa: E402
                               make_windows, preprocess, recording_group)

INPUT_DIR = DATA_DIR / "raw_keypoints"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", choices=["full", "upper", "lower"], default="full")
    parser.add_argument("--smooth", type=int, default=0, help="moving-average window, 0 = off")
    parser.add_argument("--no-filter", action="store_true", help="keep frames without a full body")
    parser.add_argument("--normalize", action="store_true", help="body-frame rotation + torso-length scaling")
    parser.add_argument("--fps30", action="store_true", help="resample 60 fps videos to 30 fps")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    cfg.update(parts=args.parts, smooth=args.smooth, full_body_filter=not args.no_filter,
               normalize=args.normalize, fps30=args.fps30)
    rng = np.random.default_rng(args.seed)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    if not class_dirs:
        sys.exit(f"No class folders in {INPUT_DIR}. Run p1 first.")
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    X = {"train": [], "val": []}
    y = {"train": [], "val": []}
    split_log = {"train": [], "val": []}

    for class_dir in class_dirs:
        groups = defaultdict(list)
        for path in sorted(class_dir.glob("*.npz")):
            groups[recording_group(path)].append(path)
        names = sorted(groups)
        if len(names) < 2:
            sys.exit(f"Class '{class_dir.name}' needs at least 2 recordings (found {len(names)}).")

        rng.shuffle(names)
        n_val = min(max(1, round(len(names) * args.val_ratio)), len(names) - 1)
        assignment = {"val": names[:n_val], "train": names[n_val:]}

        print(f"\nClass: {class_dir.name}  (label {labels[class_dir.name]})")
        for split, group_names in assignment.items():
            n_windows = 0
            for g in sorted(group_names):
                for path in groups[g]:
                    segments = preprocess(*load_sample(path, cfg), cfg)
                    windows, _ = make_windows(segments)
                    if len(windows) == 0:
                        print(f"  [{split}] {path.name}: 0 windows (too short after filtering) -> skipped")
                        continue
                    X[split].append(windows)
                    y[split] += [labels[class_dir.name]] * len(windows)
                    split_log[split].append(f"{class_dir.name}/{path.name}")
                    n_windows += len(windows)
            print(f"  {split:5s}: {len(group_names)} recordings, {n_windows} windows  {sorted(group_names)}")

    if not X["train"] or not X["val"]:
        sys.exit("No training or validation windows were created.")

    for split in ("train", "val"):
        np.save(DATASET_DIR / f"X_{split}.npy", np.concatenate(X[split]).astype(np.float32))
        np.save(DATASET_DIR / f"y_{split}.npy", np.asarray(y[split], dtype=np.int64))

    with open(DATASET_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(DATASET_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with open(DATASET_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_log, f, indent=2, ensure_ascii=False)

    Xt = np.load(DATASET_DIR / "X_train.npy")
    Xv = np.load(DATASET_DIR / "X_val.npy")
    print("\nDataset created successfully!")
    print("X_train:", Xt.shape, " X_val:", Xv.shape)
    print("Labels:", labels)
    print("Config:", cfg)


if __name__ == "__main__":
    main()
