"""FakeAVCeleb Dataset Loader with Strict Identity-Leakage-Free Partitioning.

Loads real pre-extracted Video NSG and Audio NSG features aligned by sample_id.
Supports the 4 FakeAVCeleb modality manipulation categories:
1. RealVideo-RealAudio (RVRA) [Real, label 0]
2. FakeVideo-RealAudio (FVRA) [Visual Fake, label 1]
3. RealVideo-FakeAudio (RVFA) [Acoustic Fake, label 1]
4. FakeVideo-FakeAudio (FVFA) [Multimodal Fake, label 1]

NO synthetic data fallback is performed. If real features or manifests are missing,
a clear FileNotFoundError is raised.
"""

import csv
import os
from typing import Dict, List, Optional, Tuple, Union
import torch
from torch.utils.data import Dataset

from data.multimodal_dataset.split_manager import FakeAVCelebSplitManager


class FakeAVCelebDataset(Dataset):
    """PyTorch Dataset for Real FakeAVCeleb Audio-Visual Content."""

    CATEGORIES = [
        "RealVideo-RealAudio",
        "FakeVideo-RealAudio",
        "RealVideo-FakeAudio",
        "FakeVideo-FakeAudio",
    ]

    def __init__(
        self,
        split: str = "train",
        dataset_root: str = "data/FakeAVCeleb",
        video_feat_dir: str = "data/features/video",
        audio_feat_dir: str = "data/features/audio",
        split_dir: str = "data/multimodal_dataset/splits",
        seed: int = 42,
    ):
        super().__init__()
        self.split = split
        self.video_feat_dir = video_feat_dir
        self.audio_feat_dir = audio_feat_dir
        self.samples = []  # List of dicts

        # 1. Check if pre-generated split manifest exists
        split_csv = os.path.join(split_dir, f"{split}.csv")
        if os.path.exists(split_csv):
            self._load_from_manifest(split_csv)
        else:
            # Generate split manifests via SplitManager
            print(f"[FakeAVCelebDataset] Split manifest not found at {split_csv}. Generating identity-aware splits...")
            manager = FakeAVCelebSplitManager(dataset_root=dataset_root, seed=seed)
            all_samples = manager.scan_dataset()
            tr, val, te = manager.create_leakage_free_splits(all_samples)
            manager.save_split_manifests(tr, val, te, output_dir=split_dir)

            split_map = {"train": tr, "val": val, "test": te}
            self.samples = split_map.get(split, te)

        # 2. Verify that extracted NSG feature directories exist
        if not os.path.exists(self.video_feat_dir):
            raise FileNotFoundError(
                f"[FakeAVCeleb Error] Video feature directory '{self.video_feat_dir}' does not exist!\n"
                f"Please run feature extraction first: python scripts/extract_video_features.py"
            )
        if not os.path.exists(self.audio_feat_dir):
            raise FileNotFoundError(
                f"[FakeAVCeleb Error] Audio feature directory '{self.audio_feat_dir}' does not exist!\n"
                f"Please run feature extraction first: python scripts/extract_audio_features.py"
            )

        # 3. Filter samples to those where both video and audio features exist
        valid_samples = []
        missing_count = 0
        for s in self.samples:
            s_id = s["sample_id"]
            v_p = os.path.join(self.video_feat_dir, f"{s_id}.pt")
            a_p = os.path.join(self.audio_feat_dir, f"{s_id}.pt")
            if os.path.exists(v_p) and os.path.exists(a_p):
                valid_samples.append({**s, "v_feat_path": v_p, "a_feat_path": a_p})
            else:
                missing_count += 1

        if len(valid_samples) == 0:
            raise FileNotFoundError(
                f"[FakeAVCeleb Error] Found {len(self.samples)} sample metadata records, but 0 extracted features\n"
                f"in '{self.video_feat_dir}' and '{self.audio_feat_dir}'!\n"
                f"Please run the feature extraction scripts on the real FakeAVCeleb dataset:\n"
                f"  python scripts/extract_video_features.py\n"
                f"  python scripts/extract_audio_features.py"
            )

        if missing_count > 0:
            print(f"[FakeAVCelebDataset] Split '{split}': {len(valid_samples)} valid samples (filtered {missing_count} unextracted samples).")
        else:
            print(f"[FakeAVCelebDataset] Split '{split}': Loaded {len(valid_samples)} verified audio-visual samples.")

        self.samples = valid_samples

    def _load_from_manifest(self, csv_path: str):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append({
                    "sample_id": row["sample_id"],
                    "subject_id": row["subject_id"],
                    "category": row["category"],
                    "binary_label": int(row["binary_label"]),
                    "video_path": row.get("video_path", ""),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int, str]:
        s = self.samples[idx]
        sample_id = s["sample_id"]
        bin_label = s["binary_label"]

        # Category index
        cat_name = s.get("category", "")
        cat_idx = self.CATEGORIES.index(cat_name) if cat_name in self.CATEGORIES else 0

        # Load video NSG feature: (T_v, D_v) or (D_v,)
        v_feat = torch.load(s["v_feat_path"], map_location="cpu")
        if isinstance(v_feat, dict) and "features" in v_feat:
            v_feat = v_feat["features"]

        # Load audio NSG feature: (T_a, D_a) or (D_a,)
        a_feat = torch.load(s["a_feat_path"], map_location="cpu")
        if isinstance(a_feat, dict) and "features" in a_feat:
            a_feat = a_feat["features"]

        return v_feat, a_feat, bin_label, cat_idx, sample_id
