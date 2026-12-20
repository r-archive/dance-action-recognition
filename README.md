# Which movements matter for telling dances apart?

Video-based human action recognition with MediaPipe 3D keypoints and a PyTorch MLP.
Three classes: **take_the_l** (L을 가져가), **nanigasuki** (나니가 스키), **usagi** (우사기 랩).

## 1. Environment

- Python 3.10 (conda env `ai_ml_final`)
- Install:

```bash
pip install -r requirements.txt
```

## 2. Data

Videos are NOT in this repository (personal data / copyright). Only keypoints are.

| Folder | Content |
|---|---|
| `data/raw_keypoints/<class>/*.npz` | training + validation keypoints: public YouTube videos `yt_*` (other people, links in `youtube_sources.csv`) |
| `data/test_keypoints/<class>/*.npz` | test keypoints: own recordings `*_P1_*` (a person who never appears in training) |
| `data/youtube_sources.csv` | links of the public training videos |
| `data/video_log.csv` | how each own recording was made and cut |
| `data/keypoint_quality.csv` | detection rate and full-body rate per video |

## 3. Rerun order (from the keypoints in this repo)

```bash
python scripts/p2_create_dataset.py --no-filter --parts lower   # final setting: lower-body joints only
python scripts/p3_train_mlp.py                                  # seed 42, saves checkpoints/best_mlp.pth
python scripts/p5_evaluate.py --tag final                       # test accuracy + results/confusion_matrix_final.png
```

Baseline for comparison: `python scripts/p2_create_dataset.py --no-filter`, then p3 and `p5 --tag baseline`.
Other seeds: `python scripts/p3_train_mlp.py --seed 0` (and `--seed 1`).

To start from videos instead: put videos in `data/raw_videos/<class>/` and `data/test_videos/<class>/`, then

```bash
python scripts/p1_create_raw_keypoints.py --download   # downloads yt_* videos and extracts keypoints
python scripts/p1_create_raw_keypoints.py --quality-only
```

Baseline order from the course (p1_2 → p2 → p3 → p4) still works; `p4_predict.py` predicts one file.

## 4. Demo

```bash
python scripts/p6_make_demo.py      # writes demo/demo.mp4 (not uploaded to GitHub)
```

Each frame shows the prediction of the latest 30-frame window (green = correct, red = wrong),
the probability of every class, and the whole-video result at the bottom.

## 5. Results summary

Test set = 8 own recordings (3 take_the_l, 2 nanigasuki, 3 usagi), one person who never appears in training.
One test video = 12.5 percentage points.

| Experiment | Change | Val acc | Test video acc | Test window acc |
|---|---|---|---|---|
| baseline | course MLP, all 33 joints | 0.779 | 0.375 (3/8) | 0.437 |
| filter | drop frames without visible ankles | 0.907 | 0.000 (0/6, 2 videos had no window) | 0.253 |
| normalize | body-frame rotation + torso scaling | 0.600 | 0.250 | 0.402 |
| fps30 | 60 fps training videos resampled to 30 fps | 0.743 | 0.250 | 0.402 |
| **lower** | **lower-body joints only (23-32)** | **0.921** | **0.625 (5/8)** | **0.500** |
| upper | upper-body joints only (0-22) | 0.536 | 0.250 | 0.333 |

Mean ± std over seeds 42 / 0 / 1:

| Model | Val acc | Test video acc | Test window acc |
|---|---|---|---|
| baseline (all joints) | 0.781 ± 0.025 | 0.417 ± 0.191 | 0.460 ± 0.061 |
| final (lower body) | 0.917 ± 0.004 | 0.458 ± 0.191 | 0.462 ± 0.034 |

The final model was chosen by validation accuracy (higher and more stable), not by the test set.
On the test set the difference to the baseline is within seed variation.
Most confused pair: usagi → take_the_l (all 3 usagi test videos, every seed). See `results/confusion_matrix_final.png`.
