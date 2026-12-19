
import os
import numpy as np

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUT_DIR = os.path.join(ROOT, "data", "processed")

# 후처리 데이터 불러오기
target = np.load(
    os.path.join(OUT_DIR, "take_the_l_target.npy")
)

# Smoothing
def moving_average(data, window_size):
    padding = window_size // 2

    padded = np.pad(
        data,
        ((padding, padding), (0, 0), (0, 0)),
        mode="edge"
    )

    result = np.empty_like(data, dtype=float)

    for i in range(len(data)):
        result[i] = np.mean(
            padded[i:i + window_size],
            axis=0
        )

    return result


# 3, 5, 9 프레임 비교 실험
for window in [3, 5, 9]:

    smoothed = moving_average(target, window)

    save_path = os.path.join(
        OUT_DIR,
        f"take_the_l_smooth_{window}.npy"
    )

    np.save(save_path, smoothed)

    print("Window Size:", window)
    print("Shape:", smoothed.shape)
    print("Saved:", save_path)
