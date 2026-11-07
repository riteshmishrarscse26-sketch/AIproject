"""Runner script for Audio-Only Baseline (Audio NSG).

Executes end-to-end training, checkpointing, and evaluation for audio-only deepfake detection.
Strictly requires real audio data/features; halts with error if absent.
"""

import os
import subprocess
import sys


def main():
    print("=" * 60)
    print(" Running Audio-Only Baseline (Audio NSG Acoustic Branch) ")
    print("=" * 60)

    # 1. Check/extract audio features
    print("\n[Step 1/3] Checking audio features...")
    extract_cmd = [sys.executable, "scripts/extract_audio_features.py"]
    res = subprocess.run(extract_cmd)
    if res.returncode != 0:
        print("[Error] Audio feature extraction failed or real data is missing. Halting.")
        sys.exit(res.returncode)

    # 2. Train Audio Deep MMD
    print("\n[Step 2/3] Training Audio Deep MMD...")
    train_cmd = [sys.executable, "train_audio.py", "--epochs", "15", "--generation_model", "SV2TTS"]
    res = subprocess.run(train_cmd)
    if res.returncode != 0:
        print("[Error] Training failed.")
        sys.exit(res.returncode)

    # 3. Test Audio Deep MMD
    print("\n[Step 3/3] Evaluating Audio Deep MMD...")
    test_cmd = [sys.executable, "test_audio.py", "--generation_model", "SV2TTS"]
    res = subprocess.run(test_cmd)
    if res.returncode != 0:
        print("[Error] Testing failed.")
        sys.exit(res.returncode)

    print("\n[Success] Audio-only baseline execution completed successfully!")


if __name__ == "__main__":
    main()
