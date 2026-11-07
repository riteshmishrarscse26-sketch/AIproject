"""PyTorch Dataset for Real Audio Deepfake Detection.

Loads real audio files or pre-extracted Audio NSG features.
Strictly requires real audio data; no synthetic data fallback.
"""

import csv
import os
from typing import Dict, List, Optional, Tuple, Union
import torch
from torch.utils.data import Dataset

from data.audio_dataset.audio_preprocess import AudioPreprocessor


class AudioDataset(Dataset):
    """Audio Dataset for Real Deepfake Detection."""

    def __init__(
        self,
        audio_feat_dir: str = "data/features/audio",
        audio_wav_dir: Optional[str] = "data/processed/audio_wav",
        split: str = "train",
        split_dir: str = "data/multimodal_dataset/splits",
        sample_rate: int = 16000,
        target_length_sec: float = 4.0,
        offset_sec: float = 0.0,
    ):
        super().__init__()
        self.split = split
        self.audio_feat_dir = audio_feat_dir
        self.audio_wav_dir = audio_wav_dir
        self.offset_sec = offset_sec
        self.preprocessor = AudioPreprocessor(
            sample_rate=sample_rate, target_length_sec=target_length_sec
        )
        self.samples = []  # List of (path, label, is_feature, sample_id)

        # 1. Check for split manifest CSV first
        manifest_path = os.path.join(split_dir, f"{split}.csv")
        if os.path.exists(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    s_id = row["sample_id"]
                    # Priority: pre-extracted feature (.pt)
                    feat_p = os.path.join(audio_feat_dir, f"{s_id}.pt")
                    if os.path.exists(feat_p):
                        self.samples.append((feat_p, int(row["binary_label"]), True, s_id))
                    elif audio_wav_dir:
                        wav_p = os.path.join(audio_wav_dir, f"{s_id}.wav")
                        if os.path.exists(wav_p):
                            self.samples.append((wav_p, int(row["binary_label"]), False, s_id))

        # 2. If no manifest, scan directory
        if len(self.samples) == 0:
            if not os.path.exists(audio_feat_dir) and (not audio_wav_dir or not os.path.exists(audio_wav_dir)):
                raise FileNotFoundError(
                    f"[Audio NSG Error] Neither feature directory '{audio_feat_dir}' nor WAV directory '{audio_wav_dir}' exist!\n"
                    f"Please run real audio feature extraction first:\n"
                    f"  python scripts/extract_audio_features.py"
                )

            target_dir = audio_feat_dir if os.path.exists(audio_feat_dir) else audio_wav_dir
            is_feat = (target_dir == audio_feat_dir)

            for cat in ["real", "fake", "SV2TTS", "Wav2Lip"]:
                cat_dir = os.path.join(target_dir, cat)
                if not os.path.exists(cat_dir):
                    continue
                bin_label = 0 if cat == "real" else 1
                for f in os.listdir(cat_dir):
                    if f.endswith((".pt", ".wav", ".flac", ".mp3")):
                        s_id = os.path.splitext(f)[0]
                        self.samples.append((os.path.join(cat_dir, f), bin_label, is_feat, s_id))

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"[Audio NSG Error] No audio files or pre-extracted features found for split '{split}'!\n"
                f"Please ensure real audio files or Audio NSG features are present:\n"
                f"  python scripts/extract_audio_features.py --output_dir {audio_feat_dir}"
            )

        print(f"[AudioDataset] Split '{split}': Loaded {len(self.samples)} real audio samples.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path, label, is_feat, s_id = self.samples[idx]

        if is_feat:
            feat = torch.load(path, map_location="cpu")
            if isinstance(feat, dict) and "features" in feat:
                feat = feat["features"]
            return feat, label, s_id
        else:
            mel = self.preprocessor.process_file(path, offset_sec=self.offset_sec)
            return mel, label, s_id


class PairedAudioDataset(Dataset):
    """Yields balanced pairs (real_audio, fake_audio) for Deep MMD training."""

    def __init__(self, base_dataset: AudioDataset):
        self.real_items = [
            base_dataset[i][0] for i in range(len(base_dataset)) if base_dataset.samples[i][1] == 0
        ]
        self.fake_items = [
            base_dataset[i][0] for i in range(len(base_dataset)) if base_dataset.samples[i][1] == 1
        ]
        if len(self.real_items) == 0 or len(self.fake_items) == 0:
            raise ValueError(
                f"[PairedAudioDataset Error] Cannot create training pairs: "
                f"found {len(self.real_items)} real samples and {len(self.fake_items)} fake samples."
            )
        self.length = min(len(self.real_items), len(self.fake_items))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.real_items[idx], self.fake_items[idx]
