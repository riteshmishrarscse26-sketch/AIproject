"""General Multimodal Dataset and Paired Multimodal Dataset for Deep MMD.
"""

from typing import Dict, List, Optional, Tuple, Union
import torch
from torch.utils.data import Dataset

from data.multimodal_dataset.fakeavceleb_dataset import FakeAVCelebDataset
from data.multimodal_dataset.temporal_alignment import TemporalAlignment


class MultimodalDataset(Dataset):
    """Wrapper that applies Temporal Alignment and optional Desynchronization to samples."""

    def __init__(
        self,
        base_dataset: FakeAVCelebDataset,
        target_temporal_steps: int = 16,
        alignment_method: str = "adaptive_pool",
        desync_shift_steps: int = 0,
    ):
        super().__init__()
        self.base_dataset = base_dataset
        self.alignment = TemporalAlignment(
            target_temporal_steps=target_temporal_steps,
            method=alignment_method,
        )
        self.desync_shift_steps = desync_shift_steps

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int, str]:
        v_raw, a_raw, bin_label, cat_idx, sample_id = self.base_dataset[idx]

        # Apply temporal alignment and optional desynchronization
        v_aligned, a_aligned = self.alignment(
            v_raw.unsqueeze(0),
            a_raw.unsqueeze(0),
            desync_shift_steps=self.desync_shift_steps,
        )

        return (
            v_aligned.squeeze(0),
            a_aligned.squeeze(0),
            bin_label,
            cat_idx,
            sample_id,
        )


class PairedMultimodalDataset(Dataset):
    """Yields balanced pairs of real and fake multimodal samples for Deep MMD training."""

    def __init__(self, dataset: MultimodalDataset):
        self.real_indices = [
            i for i in range(len(dataset))
            if (dataset.base_dataset.samples[i]["binary_label"] if isinstance(dataset.base_dataset.samples[i], dict)
                else dataset.base_dataset.samples[i][2]) == 0
        ]
        self.fake_indices = [
            i for i in range(len(dataset))
            if (dataset.base_dataset.samples[i]["binary_label"] if isinstance(dataset.base_dataset.samples[i], dict)
                else dataset.base_dataset.samples[i][2]) == 1
        ]
        if len(self.real_indices) == 0 or len(self.fake_indices) == 0:
            raise ValueError(
                f"[PairedMultimodalDataset Error] Found {len(self.real_indices)} real samples and "
                f"{len(self.fake_indices)} fake samples in dataset. Cannot construct training pairs."
            )
        self.dataset = dataset
        self.length = min(len(self.real_indices), len(self.fake_indices))

    def __len__(self) -> int:
        return self.length

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r_idx = self.real_indices[idx]
        f_idx = self.fake_indices[idx]

        r_v, r_a, _, _, _ = self.dataset[r_idx]
        f_v, f_a, _, _, _ = self.dataset[f_idx]

        return r_v, r_a, f_v, f_a
