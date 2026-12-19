"""p1: extract MediaPipe 3D keypoints from every video (MODIFIED from the baseline).

Changes from the baseline p1
  - processes every video in data/raw_videos/<class>/ and data/test_videos/<class>/
    (the baseline handled one hard-coded file)
  - optional: downloads the public YouTube training videos listed in data/youtube_sources.csv
  - creates a NEW Pose object for each video, so tracking from one video
    does not leak into the next one
  - writes data/keypoint_quality.csv (detection rate, full-body rate) for the report

Output format is unchanged: rows of [frame, landmark, x, y, z, visibility] in .npz,
so p1_2 / p2 / p4 can still read the files.

Usage (from the final_project folder)
  python scripts\\p1_create_raw_keypoints.py --download   # 1) download YouTube videos, then extract
  python scripts\\p1_create_raw_keypoints.py              # extract only (skips files already done)
  python scripts\\p1_create_raw_keypoints.py --force      # re-extract everything
  python scripts\\p1_create_raw_keypoints.py --quality-only   # only rebuild keypoint_quality.csv from existing .npz
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SOURCES_CSV = DATA / "youtube_sources.csv"
QUALITY_CSV = DATA / "keypoint_quality.csv"

# video folder -> keypoint folder
SPLITS = {
    "raw_videos": "raw_keypoints",    # training + validation
    "test_videos": "test_keypoints",  # test only (never used for training)
}

FULLBODY_JOINTS = [27, 28]  # left / right ankle (nose not used: hands cover the face in nanigasuki)
VIS_THRESHOLD = 0.5


def download_youtube(include_spare):
    """Download the public training videos listed in youtube_sources.csv."""
    try:
        from pytubefix import YouTube
    except ImportError:
        sys.exit("pytubefix is not installed. Run: pip install pytubefix")

    if not SOURCES_CSV.exists():
        sys.exit(f"Not found: {SOURCES_CSV}")

    with open(SOURCES_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    failures_in_a_row = 0
    for row in rows:
        if row["use"] == "spare" and not include_spare:
            continue
        out = DATA / "raw_videos" / row["label"] / row["new_name"]
        if out.exists():
            print(f"  already downloaded: {out.name}")
            continue
        if failures_in_a_row >= 2:
            print("  stopped: 2 downloads in a row failed (YouTube is refusing). Try again later.")
            break
        out.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(5)  # one request every few seconds, not a burst
        try:
            yt = YouTube(row["url"])
            stream = (yt.streams.filter(progressive=True, file_extension="mp4")
                      .order_by("resolution").desc().first()
                      or yt.streams.filter(file_extension="mp4").first())
            stream.download(output_path=str(out.parent), filename=out.name)
            print(f"  downloaded: {out.name}  <- {row['url']}")
            failures_in_a_row = 0
        except Exception as e:  # one failed video should not stop the rest
            failures_in_a_row += 1
            print(f"  FAILED: {row['url']} ({str(e)[:80]})")


def extract(video_path, out_path):
    """Run MediaPipe Pose on one video and save the world landmarks."""
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([idx, i, lm.x, -lm.y, lm.z, lm.visibility])  # y flipped (same as baseline)
        idx += 1
    cap.release()
    pose.close()

    data = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=data)

    detected = len(data) // 33
    fullbody = 0
    if detected:
        vis = data[:, 5].reshape(detected, 33)
        fullbody = int((vis[:, FULLBODY_JOINTS].min(axis=1) >= VIS_THRESHOLD).sum())
    return {
        "fps": round(fps, 2),
        "total_frames": idx,
        "detected_frames": detected,
        "detect_rate": round(detected / idx, 3) if idx else 0.0,
        "fullbody_frames": fullbody,
        "fullbody_rate": round(fullbody / idx, 3) if idx else 0.0,
    }


def quality_only():
    """Rebuild keypoint_quality.csv from existing .npz files (no re-extraction)."""
    cols = ["split", "label", "file", "fps", "total_frames", "detected_frames",
            "detect_rate", "fullbody_frames", "fullbody_rate", "upright"]
    report = []
    for video_dir, kp_dir in SPLITS.items():
        for npz in sorted((DATA / kp_dir).glob("*/*.npz")):
            video = DATA / video_dir / npz.parent.name / f"{npz.stem}.mp4"
            cap = cv2.VideoCapture(str(video))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
            fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
            cap.release()
            data = np.load(npz, allow_pickle=True)["data"].astype(float)
            detected = len(data) // 33
            fullbody, upright = 0, ""
            if detected:
                vis = data[:, 5].reshape(detected, 33)
                fullbody = int((vis[:, FULLBODY_JOINTS].min(axis=1) >= VIS_THRESHOLD).sum())
                xyz = data[:, 2:5].reshape(detected, 33, 3)
                torso = ((xyz[:, 11] + xyz[:, 12]) / 2 - (xyz[:, 23] + xyz[:, 24]) / 2).mean(axis=0)
                upright = round(float(torso[1] / (np.linalg.norm(torso) + 1e-8)), 2)  # 1 = standing, 0 = lying
            report.append({"split": kp_dir, "label": npz.parent.name, "file": video.name,
                           "fps": round(fps, 2), "total_frames": total, "detected_frames": detected,
                           "detect_rate": round(detected / total, 3) if total else "",
                           "fullbody_frames": fullbody,
                           "fullbody_rate": round(fullbody / total, 3) if total else "",
                           "upright": upright})
            print(f"  {kp_dir}/{npz.parent.name}/{npz.name}: detected {detected}/{total}, "
                  f"full body {fullbody}, upright {upright}")
    with open(QUALITY_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(report)
    print(f"Saved: {QUALITY_CSV.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="download YouTube videos first")
    parser.add_argument("--include-spare", action="store_true", help="also download the spare videos")
    parser.add_argument("--force", action="store_true", help="re-extract files that already exist")
    parser.add_argument("--quality-only", action="store_true", help="only rebuild keypoint_quality.csv")
    args = parser.parse_args()

    if args.quality_only:
        quality_only()
        return

    if args.download:
        print("[1/2] Downloading YouTube training videos")
        download_youtube(args.include_spare)

    print("[2/2] Extracting keypoints")
    report = []
    for video_dir, kp_dir in SPLITS.items():
        for class_dir in sorted(p for p in (DATA / video_dir).glob("*") if p.is_dir()):
            for video in sorted(class_dir.glob("*.mp4")):
                out = DATA / kp_dir / class_dir.name / f"{video.stem}.npz"
                if out.exists() and not args.force:
                    print(f"  skip (exists): {out.relative_to(ROOT)}")
                    continue
                t0 = time.time()
                info = extract(video, out)
                info.update(split=kp_dir, label=class_dir.name, file=video.name)
                report.append(info)
                flag = "" if info["fullbody_rate"] >= 0.9 else "  <-- check: full body often not visible"
                print(f"  {video.name}: detected {info['detect_rate']:.0%}, "
                      f"full body {info['fullbody_rate']:.0%}, {time.time() - t0:.0f}s{flag}")

    if report:
        cols = ["split", "label", "file", "fps", "total_frames", "detected_frames",
                "detect_rate", "fullbody_frames", "fullbody_rate"]
        write_header = not QUALITY_CSV.exists() or args.force
        with open(QUALITY_CSV, "w" if args.force else "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            if write_header:
                w.writeheader()
            w.writerows(report)
        print(f"\nSaved quality report: {QUALITY_CSV.relative_to(ROOT)}")
    print("Done.")


if __name__ == "__main__":
    main()
