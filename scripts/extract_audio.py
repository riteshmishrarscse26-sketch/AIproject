"""Script for demuxing and extracting 16kHz mono audio tracks from FakeAVCeleb videos.

Uses torchaudio or soundfile to extract the audio stream from each .mp4 video container
and saves standard 16 kHz mono WAV files under data/processed/audio_wav/.
Strictly requires real video files; no synthetic data fallback.
"""

import argparse
import os
import sys
from typing import Optional

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm


import subprocess
try:
    import imageio_ffmpeg
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG_EXE = "ffmpeg"


def extract_audio_from_video(
    video_path: str,
    output_wav_path: str,
    target_sample_rate: int = 16000,
) -> bool:
    """Extracts audio track from video file and saves as 16 kHz mono WAV."""
    os.makedirs(os.path.dirname(output_wav_path), exist_ok=True)

    # 1. Primary method: FFmpeg (rock-solid demuxing of any MP4/AVI audio stream)
    try:
        cmd = [
            FFMPEG_EXE,
            "-y",
            "-loglevel", "error",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(target_sample_rate),
            "-ac", "1",
            output_wav_path,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 100:
            return True
    except Exception:
        pass

    # 2. Secondary fallback: torchaudio / soundfile
    try:
        waveform, sr = torchaudio.load(video_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != target_sample_rate:
            resample_tf = torchaudio.transforms.Resample(sr, target_sample_rate)
            waveform = resample_tf(waveform)
        audio_np = waveform.squeeze().cpu().numpy()
        sf.write(output_wav_path, audio_np, target_sample_rate)
        return True
    except Exception as e:
        raise ValueError(f"Could not extract audio track from {video_path}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Extract audio tracks from FakeAVCeleb videos")
    parser.add_argument("--input_dir", type=str, default="data/FakeAVCeleb")
    parser.add_argument("--output_dir", type=str, default="data/processed/audio_wav")
    parser.add_argument("--sample_rate", type=int, default=16000)
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        raise FileNotFoundError(
            f"[Extract Audio Error] Dataset input directory '{args.input_dir}' not found!\n"
            f"Please download and place real FakeAVCeleb .mp4 clips in '{args.input_dir}'."
        )

    # Collect video files
    video_files = []
    for root, _, files in os.walk(args.input_dir):
        for f in files:
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                video_files.append(os.path.join(root, f))

    if len(video_files) == 0:
        raise FileNotFoundError(
            f"[Extract Audio Error] No .mp4/.avi video files found in '{args.input_dir}'!\n"
            f"Please place real FakeAVCeleb videos in '{args.input_dir}' before running extraction."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[Extract Audio] Found {len(video_files)} real videos in {args.input_dir}.")
    print(f"[Extract Audio] Extracting audio tracks -> {args.output_dir}")

    success_count = 0
    for v_path in tqdm(video_files, desc="Extracting audio tracks"):
        rel_path = os.path.relpath(v_path, args.input_dir)
        sample_id = os.path.splitext(rel_path.replace(os.sep, "_"))[0]
        out_wav_path = os.path.join(args.output_dir, f"{sample_id}.wav")

        try:
            extract_audio_from_video(v_path, out_wav_path, target_sample_rate=args.sample_rate)
            success_count += 1
        except Exception as e:
            print(f"[Extract Audio Warning] Skipping audio in {v_path}: {e}")

    print(f"[Extract Audio] Successfully processed audio for {success_count}/{len(video_files)} videos.")


if __name__ == "__main__":
    main()
