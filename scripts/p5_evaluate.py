"""p5: evaluate the trained model on the TEST videos (NEW FILE).

Test videos live in data/test_keypoints/<class>/ and are never used by p2/p3.
One prediction per video = average of the window probabilities (same rule as p4).

Outputs (results/)
  confusion_matrix.png and confusion_matrix_<tag>.png   video-level confusion matrix
  classification_report_<tag>.txt                       precision / recall / F1 per class
  test_predictions_<tag>.csv                            one row per test video
  experiments.csv                                       one row added per run (for the experiment table)

Usage
  python scripts\\p5_evaluate.py --tag baseline
  python scripts\\p5_evaluate.py --tag upper_body
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.dance_utils import (DATA_DIR, DISPLAY_NAMES, RESULTS_DIR, angle_of,  # noqa: E402
                               load_config, load_labels, load_npz, load_sample, make_windows, preprocess)
from p3_train_mlp import ActionMLP  # noqa: E402

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
TEST_DIR = DATA_DIR / "test_keypoints"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="baseline", help="name of this experiment")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    labels, id_to_label = load_labels()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActionMLP(input_size=cfg["seq_length"] * 99, num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    rows, y_true, y_pred = [], [], []
    win_correct = win_total = 0
    for class_name, class_id in labels.items():
        for path in sorted((TEST_DIR / class_name).glob("*.npz")):
            X, _ = make_windows(preprocess(*load_sample(path, cfg), cfg))
            if len(X) == 0:
                print(f"  {path.name}: no full-body window -> not evaluated (write this in the report)")
                continue
            with torch.no_grad():
                probs = torch.softmax(model(torch.from_numpy(X).to(device)), dim=1).cpu().numpy()
            avg = probs.mean(axis=0)
            pred = int(avg.argmax())
            win_correct += int((probs.argmax(axis=1) == class_id).sum())
            win_total += len(probs)
            y_true.append(class_id)
            y_pred.append(pred)
            rows.append({
                "file": path.name, "angle": angle_of(path), "true": class_name,
                "pred": id_to_label[pred], "correct": pred == class_id,
                "confidence": round(float(avg[pred]), 3), "windows": len(X),
                **{f"p_{id_to_label[i]}": round(float(p), 3) for i, p in enumerate(avg)},
            })
            mark = "OK " if pred == class_id else "XX "
            print(f"  {mark}{path.name:35s} true={class_name:11s} pred={id_to_label[pred]:11s} "
                  f"conf={avg[pred]:.2f}")

    if not rows:
        sys.exit(f"No test keypoints found in {TEST_DIR}. Film test videos and run p1.")

    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = list(range(len(labels)))
    names = [DISPLAY_NAMES.get(id_to_label[i], id_to_label[i]) for i in ids]
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    disp = ConfusionMatrixDisplay(cm, display_labels=names)
    disp.plot(cmap="Blues", colorbar=False)
    plt.title(f"Test videos ({args.tag})")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.savefig(RESULTS_DIR / f"confusion_matrix_{args.tag}.png", dpi=150)
    plt.close()

    report = classification_report(y_true, y_pred, labels=ids, target_names=names, zero_division=0)
    (RESULTS_DIR / f"classification_report_{args.tag}.txt").write_text(report, encoding="utf-8")

    with open(RESULTS_DIR / f"test_predictions_{args.tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    video_acc = float(np.mean([r["correct"] for r in rows]))
    window_acc = win_correct / win_total
    by_angle = {}
    for r in rows:
        by_angle.setdefault(r["angle"], []).append(r["correct"])

    summary_path = RESULTS_DIR / "train_summary.json"
    train = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    exp_path = RESULTS_DIR / "experiments.csv"
    new_file = not exp_path.exists()
    with open(exp_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["tag", "fps30", "normalize", "parts", "smooth", "full_body_filter", "seed", "best_val_acc",
                        "test_video_acc", "test_window_acc", "test_videos"])
        w.writerow([args.tag, cfg.get("fps30", False), cfg.get("normalize", False), cfg["parts"], cfg["smooth"], cfg["full_body_filter"], train.get("seed"),
                    train.get("best_val_acc"), round(video_acc, 3), round(window_acc, 3), len(rows)])

    print("\n" + report)
    print(f"Video-level test accuracy : {video_acc:.3f}  ({sum(r['correct'] for r in rows)}/{len(rows)})")
    print(f"Window-level test accuracy: {window_acc:.3f}  ({win_correct}/{win_total})")
    for angle, c in by_angle.items():
        print(f"  angle {angle:7s}: {np.mean(c):.3f} ({sum(c)}/{len(c)})")
    print(f"\nSaved to results/: confusion_matrix_{args.tag}.png, classification_report_{args.tag}.txt, "
          f"test_predictions_{args.tag}.csv, experiments.csv")


if __name__ == "__main__":
    main()
