"""Script for extracting Video NSG features from real video frames.

Computes spatiotemporal score dynamics from real video frame sequences and
saves pre-computed video NSG features (.pt files) under data/features/video/.
Strictly requires real frame files; no synthetic data fallback.
"""

import argparse
import os
import sys

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


class VideoNSGFeatureExtractor(nn.Module):
    """Spatiotemporal feature extractor computing video NSG dynamics."""

    def __init__(self, in_channels: int = 3, feature_dim: int = 256):
        super().__init__()
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.temporal_proj = nn.Linear(64 * 4 * 4, feature_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Args:

            frames: (T, C, H, W) or (B, T, C, H, W)

        Returns:
            nsg_feats: (T, feature_dim) or (B, T, feature_dim)
        """
        has_batch = frames.dim() == 5
        if not has_batch:
            frames = frames.unsqueeze(0)

        b, t, c, h, w = frames.shape
        frames_flat = frames.view(b * t, c, h, w)
        spatial_feats = self.spatial_encoder(frames_flat)
        spatial_feats = spatial_feats.view(b, t, -1)
        seq_feats = self.temporal_proj(spatial_feats)

        # Spatiotemporal gradient: spatial probability score gradient relative to temporal motion
        delta = torch.zeros_like(seq_feats)
        delta[:, 1:, :] = seq_feats[:, 1:, :] - seq_feats[:, :-1, :]
        nsg_feats = F.normalize(seq_feats + 0.5 * delta, p=2, dim=-1)

        if not has_batch:
            return nsg_feats.squeeze(0)
        return nsg_feats


def main():
    parser = argparse.ArgumentParser(description="Extract Video NSG Features from Real Frames")
    parser.add_argument("--video_frames_dir", type=str, default="data/processed/video_frames")
    parser.add_argument("--output_dir", type=str, default="data/features/video")
    parser.add_argument("--feature_dim", type=int, default=256)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if not os.path.exists(args.video_frames_dir):
        raise FileNotFoundError(
            f"[Extract Video Features Error] Video frames directory '{args.video_frames_dir}' not found!\n"
            f"Please run frame extraction first: python scripts/extract_video.py"
        )

    files = []
    for root, _, fs in os.walk(args.video_frames_dir):
        for f in fs:
            if f.endswith((".pt", ".npy")):
                files.append(os.path.join(root, f))

    if len(files) == 0:
        raise FileNotFoundError(
            f"[Extract Video Features Error] No frame tensor files (.pt) found in '{args.video_frames_dir}'!\n"
            f"Please run frame extraction first:\n"
            f"  python scripts/extract_video.py --input_dir data/FakeAVCeleb --output_dir {args.video_frames_dir}"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    extractor = VideoNSGFeatureExtractor(feature_dim=args.feature_dim).to(device)
    extractor.eval()

    print(f"[Extract Video Features] Found {len(files)} real frame tensors in {args.video_frames_dir}.")
    print(f"[Extract Video Features] Extracting Video NSG features -> {args.output_dir}")

    success_count = 0
    for f_path in tqdm(files, desc="Extracting Video NSG features"):
        sample_id = os.path.splitext(os.path.basename(f_path))[0]
        out_path = os.path.join(args.output_dir, f"{sample_id}.pt")

        try:
            frames = torch.load(f_path, map_location=device)
            with torch.no_grad():
                v_feat = extractor(frames)
            torch.save(v_feat.cpu(), out_path)
            success_count += 1
        except Exception as e:
            print(f"[Extract Video Features Warning] Error processing {f_path}: {e}")

    print(f"[Extract Video Features] Extraction complete: {success_count}/{len(files)} features saved.")


if __name__ == "__main__":
    main()
