"""Runner script for Video-Only Baseline (NSG-VD).

Executes end-to-end training, checkpointing, and evaluation for video-only deepfake detection.
Strictly requires real video data/features; halts with error if absent.
"""

import os
import subprocess
import sys


def main():
    print("=" * 60)
    print(" Running Video-Only Baseline (NSG-VD Visual Branch) ")
    print("=" * 60)

    # 1. Check/extract video features
    print("\n[Step 1/3] Checking video features...")
    extract_cmd = [sys.executable, "scripts/extract_video_features.py"]
    res = subprocess.run(extract_cmd)
    if res.returncode != 0:
        print("[Error] Video feature extraction failed or real data is missing. Halting.")
        sys.exit(res.returncode)

    # 2. Train Video Deep MMD
    print("\n[Step 2/3] Training Video Deep MMD...")
    train_cmd = [sys.executable, "train_dMMD.py", "--epochs", "15", "--generation_model", "SEINE"]
    res = subprocess.run(train_cmd)
    if res.returncode != 0:
        print("[Error] Training failed.")
        sys.exit(res.returncode)

    # 3. Test Video Deep MMD
    print("\n[Step 3/3] Evaluating Video Deep MMD...")
    test_cmd = [sys.executable, "test_dMMD.py", "--generation_model", "SEINE"]
    res = subprocess.run(test_cmd)
    if res.returncode != 0:
        print("[Error] Testing failed.")
        sys.exit(res.returncode)

    print("\n[Success] Video-only baseline execution completed successfully!")


if __name__ == "__main__":
    main()
