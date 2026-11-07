"""Model checkpoint loading and saving utilities.
"""

import os
from typing import Any, Dict, Optional
import torch


def save_checkpoint(
    state: Dict[str, Any],
    save_dir: str,
    filename: str = "checkpoint.pth",
):
    """Saves checkpoint dictionary to disk."""
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, filename)
    torch.save(state, save_path)
    print(f"[Checkpoint] Saved checkpoint to {save_path}")


def load_checkpoint(
    checkpoint_path: str,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Loads checkpoint dictionary from disk."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location=device)
    print(f"[Checkpoint] Successfully loaded checkpoint from {checkpoint_path}")
    return state
