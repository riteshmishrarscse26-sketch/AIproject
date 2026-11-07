"""Script for extracting video frames from real FakeAVCeleb videos.

Extracts uniform frames (T x C x H x W) normalized to [0, 1] from each .mp4 video
and saves them as PyTorch tensors under data/processed/video_frames/.
Strictly requires real video files; no synthetic data fallback.
"""

import argparse
import os
import sys
from typing import Optional

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def extract_frames_from_video(
    video_path: str,
    num_frames: int = 16,
    frame_size: int = 224,
) -> torch.Tensor:
    """Reads video file using OpenCV and extracts num_frames uniformly resized to frame_size."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        total_frames = len(frames)
        cap.release()
        if total_frames == 0:
            raise ValueError(f"Video file {video_path} has 0 decodable frames!")
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        selected_frames = [frames[i] for i in frame_indices]
    else:
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        selected_frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                selected_frames.append(frame)
        cap.release()

        # If sparse seeking missed frames, read sequentially
        if len(selected_frames) < num_frames:
            cap = cv2.VideoCapture(video_path)
            all_frames = []
            while len(all_frames) < num_frames * 4:
                ret, frame = cap.read()
                if not ret:
                    break
                all_frames.append(frame)
            cap.release()
            if len(all_frames) == 0:
                raise ValueError(f"Failed to read any frames from: {video_path}")
            idx_seq = np.linspace(0, len(all_frames) - 1, num_frames, dtype=int)
            selected_frames = [all_frames[i] for i in idx_seq]

    # Convert to RGB, resize, and normalize to tensor (T, 3, H, W)
    tensor_list = []
    for frame in selected_frames:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (frame_size, frame_size))
        frame_norm = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0
        tensor_list.append(frame_norm)

    return torch.stack(tensor_list)  # (num_frames, 3, frame_size, frame_size)


def main():
    parser = argparse.ArgumentParser(description="Extract video frames from FakeAVCeleb")
    parser.add_argument("--input_dir", type=str, default="data/FakeAVCeleb")
    parser.add_argument("--output_dir", type=str, default="data/processed/video_frames")
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--frame_size", type=int, default=224)
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        raise FileNotFoundError(
            f"[Extract Video Error] Dataset input directory '{args.input_dir}' not found!\n"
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
            f"[Extract Video Error] No .mp4/.avi video files found in '{args.input_dir}'!\n"
            f"Please place real FakeAVCeleb videos in '{args.input_dir}' before running extraction."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[Extract Video] Found {len(video_files)} real videos in {args.input_dir}.")
    print(f"[Extract Video] Extracting frames -> {args.output_dir}")

    success_count = 0
    for v_path in tqdm(video_files, desc="Extracting video frames"):
        rel_path = os.path.relpath(v_path, args.input_dir)
        sample_id = os.path.splitext(rel_path.replace(os.sep, "_"))[0]
        out_path = os.path.join(args.output_dir, f"{sample_id}.pt")

        try:
            frames = extract_frames_from_video(v_path, args.num_frames, args.frame_size)
            torch.save(frames, out_path)
            success_count += 1
        except Exception as e:
            print(f"[Extract Video Warning] Skipping {v_path}: {e}")

    print(f"[Extract Video] Successfully processed {success_count}/{len(video_files)} videos.")


if __name__ == "__main__":
    main()
