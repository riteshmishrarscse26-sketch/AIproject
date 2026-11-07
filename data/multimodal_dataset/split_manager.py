"""Identity-aware Split Manager for FakeAVCeleb Dataset.

Performs subject-level (idXXXX) partitioning across Train, Validation, and Test
sets to strictly guarantee zero identity leakage between splits.
"""

import csv
import os
import re
from typing import Dict, List, Optional, Tuple
import numpy as np


class FakeAVCelebSplitManager:
    """Manages identity-leakage-free data splitting for FakeAVCeleb."""

    CATEGORIES = [
        "RealVideo-RealAudio",
        "FakeVideo-RealAudio",
        "RealVideo-FakeAudio",
        "FakeVideo-FakeAudio",
    ]

    def __init__(
        self,
        dataset_root: str = "data/FakeAVCeleb",
        meta_csv_path: Optional[str] = None,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ):
        self.dataset_root = dataset_root
        self.meta_csv_path = meta_csv_path or os.path.join(dataset_root, "meta_data.csv")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def extract_subject_id(self, path_str: str) -> str:
        """Extracts subject identity ID (e.g. id0001, id01234) from file path."""
        # Try matching id followed by digits
        match = re.search(r"(id\d+)", path_str, re.IGNORECASE)
        if match:
            return match.group(1).lower()

        # Fallback to parent directory name if matching pattern
        parts = os.path.normpath(path_str).split(os.sep)
        for part in reversed(parts[:-1]):
            if part.lower().startswith("id"):
                return part.lower()

        # If no subject ID pattern found, use parent folder as identity group
        if len(parts) >= 2:
            return parts[-2].lower()
        return "unknown_id"

    def scan_dataset(self) -> List[Dict[str, any]]:
        """Scans dataset directory or parses meta_data.csv to catalog all real samples."""
        if not os.path.exists(self.dataset_root):
            raise FileNotFoundError(
                f"[FakeAVCeleb Error] Dataset root directory '{self.dataset_root}' does not exist!\n"
                f"Please place the real FakeAVCeleb dataset into '{self.dataset_root}'.\n"
                f"Expected categories: {self.CATEGORIES}"
            )

        samples = []

        # 1. Parse meta_data.csv if available
        if os.path.exists(self.meta_csv_path):
            print(f"[SplitManager] Found metadata file: {self.meta_csv_path}")
            with open(self.meta_csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Resolve path
                    rel_p = row.get("path") or row.get("source") or ""
                    full_p = os.path.join(self.dataset_root, rel_p)
                    cat = row.get("category") or ""
                    if not cat and "type" in row:
                        cat = row["type"]

                    sub_id = row.get("source") or self.extract_subject_id(rel_p)
                    bin_label = 0 if "RealVideo-RealAudio" in cat else 1
                    sample_id = os.path.splitext(os.path.basename(rel_p))[0] or f"sample_{len(samples):05d}"

                    samples.append({
                        "sample_id": sample_id,
                        "subject_id": sub_id.lower(),
                        "category": cat,
                        "binary_label": bin_label,
                        "video_path": full_p,
                        "rel_path": rel_p,
                    })

        # 2. If no CSV or empty CSV, perform recursive filesystem scan
        if len(samples) == 0:
            print(f"[SplitManager] Scanning filesystem under: {self.dataset_root}")
            for cat in self.CATEGORIES:
                cat_dir = os.path.join(self.dataset_root, cat)
                if not os.path.exists(cat_dir):
                    continue

                for root, _, files in os.walk(cat_dir):
                    for file in files:
                        if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                            full_path = os.path.join(root, file)
                            rel_path = os.path.relpath(full_path, self.dataset_root)
                            sample_id = os.path.splitext(rel_path.replace(os.sep, "_"))[0]
                            sub_id = self.extract_subject_id(full_path)
                            bin_label = 0 if cat == "RealVideo-RealAudio" else 1

                            samples.append({
                                "sample_id": sample_id,
                                "subject_id": sub_id,
                                "category": cat,
                                "binary_label": bin_label,
                                "video_path": full_path,
                                "rel_path": rel_path,
                            })

        if len(samples) == 0:
            raise FileNotFoundError(
                f"[FakeAVCeleb Error] No video files found in '{self.dataset_root}'!\n"
                f"Please ensure real FakeAVCeleb .mp4 clips are present in:\n"
                f"  - {os.path.join(self.dataset_root, 'RealVideo-RealAudio')}\n"
                f"  - {os.path.join(self.dataset_root, 'FakeVideo-RealAudio')}\n"
                f"  - {os.path.join(self.dataset_root, 'RealVideo-FakeAudio')}\n"
                f"  - {os.path.join(self.dataset_root, 'FakeVideo-FakeAudio')}"
            )

        print(f"[SplitManager] Successfully cataloged {len(samples)} real video samples.")
        return samples

    def create_leakage_free_splits(
        self, samples: List[Dict[str, any]]
    ) -> Tuple[List[Dict[str, any]], List[Dict[str, any]], List[Dict[str, any]]]:
        """Partitions samples into disjoint sets based strictly on subject identity (subject_id)."""
        rng = np.random.RandomState(self.seed)

        # Collect unique identities
        unique_subjects = sorted(list(set(s["subject_id"] for s in samples)))
        rng.shuffle(unique_subjects)

        n_total_subj = len(unique_subjects)
        if n_total_subj >= 3:
            n_val_subj = max(1, int(round(n_total_subj * self.val_ratio)))
            n_test_subj = max(1, int(round(n_total_subj * self.test_ratio)))
            # Ensure train has at least 1 subject
            while n_total_subj - n_val_subj - n_test_subj < 1 and (n_val_subj > 1 or n_test_subj > 1):
                if n_val_subj >= n_test_subj and n_val_subj > 1:
                    n_val_subj -= 1
                elif n_test_subj > 1:
                    n_test_subj -= 1
            n_train_subj = n_total_subj - n_val_subj - n_test_subj
            train_subjects = set(unique_subjects[:n_train_subj])
            val_subjects = set(unique_subjects[n_train_subj : n_train_subj + n_val_subj])
            test_subjects = set(unique_subjects[n_train_subj + n_val_subj :])
        else:
            train_subjects = set(unique_subjects)
            val_subjects = set(unique_subjects)
            test_subjects = set(unique_subjects)

        # Verify disjointness
        assert train_subjects.isdisjoint(val_subjects), "Identity leakage detected between Train and Val!"
        assert train_subjects.isdisjoint(test_subjects), "Identity leakage detected between Train and Test!"
        assert val_subjects.isdisjoint(test_subjects), "Identity leakage detected between Val and Test!"

        train_samples = [s for s in samples if s["subject_id"] in train_subjects]
        val_samples = [s for s in samples if s["subject_id"] in val_subjects]
        test_samples = [s for s in samples if s["subject_id"] in test_subjects]

        print(f"[SplitManager] Identity Split (Seed {self.seed}):")
        print(f"  Train: {len(train_subjects)} subjects, {len(train_samples)} samples")
        print(f"  Val:   {len(val_subjects)} subjects, {len(val_samples)} samples")
        print(f"  Test:  {len(test_subjects)} subjects, {len(test_samples)} samples")

        return train_samples, val_samples, test_samples

    def save_split_manifests(
        self,
        train_samples: List[Dict[str, any]],
        val_samples: List[Dict[str, any]],
        test_samples: List[Dict[str, any]],
        output_dir: str = "data/multimodal_dataset/splits",
    ):
        """Saves split manifests to CSV files for reproducibility."""
        os.makedirs(output_dir, exist_ok=True)
        splits = [("train.csv", train_samples), ("val.csv", val_samples), ("test.csv", test_samples)]

        fieldnames = ["sample_id", "subject_id", "category", "binary_label", "video_path", "rel_path"]

        for fname, sample_list in splits:
            fpath = os.path.join(output_dir, fname)
            with open(fpath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for s in sample_list:
                    writer.writerow(s)
            print(f"[SplitManager] Saved split manifest to: {fpath}")
