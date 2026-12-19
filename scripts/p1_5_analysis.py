
import os
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DIR = os.path.join(ROOT, "data", "processed")

datasets = {
    "Raw": np.load(os.path.join(DIR, "take_the_l_raw.npy")),
    "Target": np.load(os.path.join(DIR, "take_the_l_target.npy")),
    "Smooth 3": np.load(os.path.join(DIR, "take_the_l_smooth_3.npy")),
    "Smooth 5": np.load(os.path.join(DIR, "take_the_l_smooth_5.npy")),
    "Smooth 9": np.load(os.path.join(DIR, "take_the_l_smooth_9.npy"))
}

# 관절 좌표의 급격한 변화량 계산
def calculate_jitter(data):
    diff = np.diff(data, n=2, axis=0)
    return np.mean(np.linalg.norm(diff, axis=-1))

scores = []

for name, data in datasets.items():
    score = calculate_jitter(data)
    scores.append(score)
    print(f"{name}: {score:.6f}")

# 그래프 1: 관절 움직임 안정성 비교
plt.figure(figsize=(8, 5))
plt.bar(
    datasets.keys(),
    scores,
    color=["gray", "orange", "skyblue", "seagreen", "mediumpurple"]
)
plt.title("Joint Motion Stability Comparison")
plt.ylabel("Mean Second Difference")
plt.tight_layout()
plt.savefig(os.path.join(DIR, "jitter_comparison.png"), dpi=300)
plt.close()

# 그래프 2: 발목 높이 비교
plt.figure(figsize=(12, 5))

for name, data in datasets.items():
    plt.plot(data[:, 27, 1], label=name)

plt.title("Left Ankle Height Comparison")
plt.xlabel("Frame")
plt.ylabel("Y Position")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(DIR, "ankle_comparison.png"), dpi=300)
plt.close()

print("Analysis Complete!")
