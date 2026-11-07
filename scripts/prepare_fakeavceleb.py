"""Script for verifying FakeAVCeleb dataset and creating identity-leakage-free splits.

Parses the real FakeAVCeleb video collection, verifies metadata, and generates
reproducible train/val/test split manifests based strictly on subject identity (idXXXX).
Strictly requires real data; no synthetic data fallback.
"""

import argparse
import os
import sys

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.multimodal_dataset.split_manager import FakeAVCelebSplitManager


def main():
    parser = argparse.ArgumentParser(description="Prepare real FakeAVCeleb identity splits")
    parser.add_argument("--root_dir", type=str, default="data/FakeAVCeleb")
    parser.add_argument("--meta_csv", type=str, default=None)
    parser.add_argument("--output_split_dir", type=str, default="data/multimodal_dataset/splits")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 65)
    print(" FakeAVCeleb Identity-Aware Dataset Preparation ")
    print("=" * 65)

    manager = FakeAVCelebSplitManager(
        dataset_root=args.root_dir,
        meta_csv_path=args.meta_csv,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    try:
        samples = manager.scan_dataset()
        tr, val, te = manager.create_leakage_free_splits(samples)
        manager.save_split_manifests(tr, val, te, output_dir=args.output_split_dir)
        print("\n[Success] Dataset splits successfully generated with zero identity leakage.")
    except FileNotFoundError as e:
        print(f"\n{e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
