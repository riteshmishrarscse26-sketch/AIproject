"""Script for extracting Audio NSG features from real audio files.

Passes real log-Mel spectrograms through the Audio Diffusion Score Estimator and
Audio NSG Extractor to compute pre-computed audio score features (.pt files)
under data/features/audio/.
Strictly requires real audio files; no synthetic data fallback.
"""

import argparse
import os
import sys

# Ensure project root is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from tqdm import tqdm

from data.audio_dataset.audio_preprocess import AudioPreprocessor
from models.audio.audio_encoder import AudioNSGEncoder


def main():
    parser = argparse.ArgumentParser(description="Extract Audio NSG Features from Real Audio")
    parser.add_argument("--audio_dir", type=str, default="data/processed/audio_wav")
    parser.add_argument("--output_dir", type=str, default="data/features/audio")
    parser.add_argument("--feature_dim", type=int, default=256)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if not os.path.exists(args.audio_dir):
        raise FileNotFoundError(
            f"[Extract Audio Features Error] Audio directory '{args.audio_dir}' not found!\n"
            f"Please run audio extraction first: python scripts/extract_audio.py"
        )

    files = []
    for root, _, fs in os.walk(args.audio_dir):
        for f in fs:
            if f.endswith((".wav", ".mp3", ".flac")):
                files.append(os.path.join(root, f))

    if len(files) == 0:
        raise FileNotFoundError(
            f"[Extract Audio Features Error] No audio WAV files found in '{args.audio_dir}'!\n"
            f"Please run audio extraction first:\n"
            f"  python scripts/extract_audio.py --input_dir data/FakeAVCeleb --output_dir {args.audio_dir}"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    preprocessor = AudioPreprocessor(sample_rate=args.sample_rate)
    encoder = AudioNSGEncoder(
        feature_dim=args.feature_dim,
        score_checkpoint=args.checkpoint,
    ).to(device)
    encoder.eval()

    print(f"[Extract Audio Features] Found {len(files)} real audio files in {args.audio_dir}.")
    print(f"[Extract Audio Features] Extracting Audio NSG features -> {args.output_dir}")

    success_count = 0
    for a_path in tqdm(files, desc="Extracting Audio NSG features"):
        sample_id = os.path.splitext(os.path.basename(a_path))[0]
        out_path = os.path.join(args.output_dir, f"{sample_id}.pt")

        try:
            mel = preprocessor.process_file(a_path).unsqueeze(0).to(device)
            with torch.no_grad():
                seq_feat, _ = encoder(mel)
            torch.save(seq_feat.squeeze(0).cpu(), out_path)
            success_count += 1
        except Exception as e:
            print(f"[Extract Audio Features Warning] Error processing {a_path}: {e}")

    print(f"[Extract Audio Features] Extraction complete: {success_count}/{len(files)} features saved.")


if __name__ == "__main__":
    main()
