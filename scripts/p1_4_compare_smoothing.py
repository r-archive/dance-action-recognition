
import os
import sys
import numpy as np

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser

OUT_DIR = os.path.join(ROOT, "data", "processed")

# 비교할 Smoothing 크기
WINDOW = 5

# 교수님 기본 후처리 데이터
target = np.load(
    os.path.join(OUT_DIR, "take_the_l_target.npy")
)

# Smoothing 적용 데이터
smooth = np.load(
    os.path.join(
        OUT_DIR,
        f"take_the_l_smooth_{WINDOW}.npy"
    )
)

print("Target Shape:", target.shape)
print("Smoothed Shape:", smooth.shape)
print("Window Size:", WINDOW)

# 두 데이터를 동시에 재생
vis = PoseViser(fps=30)

vis.play_two_sequences(
    target,
    smooth,
    offset=1.5
)
