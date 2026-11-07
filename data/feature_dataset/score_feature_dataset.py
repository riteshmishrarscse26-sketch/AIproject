"""Score Feature Dataset for Video NSG features.

Loads pre-extracted video NSG features for training and evaluating
the Deep MMD detection model (NSG-VD).
Strictly requires real feature files; no synthetic data fallback.
"""

import csv
import os
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset


class ScoreFeatureDataset(Dataset):
    """Dataset for Real Video NSG features."""

    def __init__(
        self,
        feature_dir: str = "data/features/video",
        split: str = "train",
        generation_model: str = "SEINE",
        split_dir: str = "data/multimodal_dataset/splits",
    ):
        super().__init__()
        self.feature_dir = feature_dir
        self.split = split
        self.generation_model = generation_model
        self.samples = []  # List of (feat_path, label, sample_id)

        # 1. Check for split manifest CSV first
        manifest_path = os.path.join(split_dir, f"{split}.csv")
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    s_id = row["sample_id"]
                    f_path = os.path.join(feature_dir, f"{s_id}.pt")
                    if os.path.exists(f_path):
                        self.samples.append((f_path, int(row["binary_label"]), s_id))

        # 2. If no manifest, check subdirectories (real vs fake/generation_model)
        if len(self.samples) == 0:
            if not os.path.exists(feature_dir):
                raise FileNotFoundError(
                    f"[Video NSG Error] Feature directory '{feature_dir}' does not exist!\n"
                    f"Please run video feature extraction first: python scripts/extract_video_features.py"
                )

            # Check for real vs generation_model folders
            real_dir = os.path.join(feature_dir, "real")
            fake_dir = os.path.join(feature_dir, generation_model)

            real_files = []
            fake_files = []
            if os.path.exists(real_dir):
                real_files = [os.path.join(real_dir, f) for f in os.listdir(real_dir) if f.endswith((".pt", ".npy"))]
            if os.path.exists(fake_dir):
                fake_files = [os.path.join(fake_dir, f) for f in os.listdir(fake_dir) if f.endswith((".pt", ".npy"))]

            for p in real_files:
                self.samples.append((p, 0, os.path.splitext(os.path.basename(p))[0]))
            for p in fake_files:
                self.samples.append((p, 1, os.path.splitext(os.path.basename(p))[0]))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"[Video NSG Error] No video feature files (.pt) found in '{feature_dir}' for split '{split}'!\n"
                f"Please ensure real video NSG features have been extracted:\n"
                f"  python scripts/extract_video_features.py --output_dir {feature_dir}"
            )

        print(f"[ScoreFeatureDataset] Split '{split}': Loaded {len(self.samples)} video NSG feature files.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        f_path, label, s_id = self.samples[idx]
        feat = torch.load(f_path, map_location="cpu")
        if isinstance(feat, dict) and "features" in feat:
            feat = feat["features"]
        return feat, label, s_id


class PairedScoreFeatureDataset(Dataset):
    """Yields balanced pairs (real_feature, fake_feature) for Deep MMD training."""

    def __init__(self, base_dataset: ScoreFeatureDataset):
        self.real_items = [
            base_dataset[i][0] for i in range(len(base_dataset)) if base_dataset.samples[i][1] == 0
        ]
        self.fake_items = [
            base_dataset[i][0] for i in range(len(base_dataset)) if base_dataset.samples[i][1] == 1
        ]
        if len(self.real_items) == 0 or len(self.fake_items) == 0:
            raise ValueError(
                f"[PairedScoreFeatureDataset Error] Cannot create training pairs: "
                f"found {len(self.real_items)} real samples and {len(self.fake_items)} fake samples."
            )
        self.length = min(len(self.real_items), len(self.fake_items))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.real_items[idx], self.fake_items[idx]
