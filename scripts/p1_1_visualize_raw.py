
import os
import sys

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, ROOT)

from scripts.p1_2_post_processing import load_raw_keypoints
from utils.viser_test import PoseViser

# 1. 원본 모션 데이터 불러오기
path = os.path.join(
    ROOT, "data", "raw_keypoints", "take_the_l.npz"
)

raw_seq = load_raw_keypoints(path)

# 2. 데이터 구조 확인
print("Raw Motion Shape:", raw_seq.shape)

# 3. 시각화 코드 실행
vis = PoseViser(fps=30)
vis.play_sequence(raw_seq)
