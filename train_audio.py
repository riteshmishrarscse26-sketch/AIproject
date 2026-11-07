"""Training script for Audio Deep MMD (Audio NSG Branch).

Optimizes the Audio NSG encoder and Deep MMD projection to maximize discrepancy
between real acoustic dynamics and AI-generated audio (e.g. SV2TTS, Wav2Lip).
"""

import argparse
import os
import yaml
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.audio_dataset.audio_dataset import AudioDataset, PairedAudioDataset
from models.audio.audio_encoder import AudioNSGEncoder
from models.deep_mmd import DeepMMD
from utils.checkpoint import save_checkpoint
from utils.metrics import evaluate_detection, print_metrics_summary


def parse_args():
    parser = argparse.ArgumentParser(description="Train Audio Deep MMD")
    parser.add_argument("--config", type=str, default="configs/audio.yaml")
    parser.add_argument("--generation_model", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = {}
    if os.path.exists(args.config):
        with open(args.config, "r") as f:
            cfg = yaml.safe_load(f)

    gen_model = args.generation_model or cfg.get("data", {}).get("generation_model", "SV2TTS")
    epochs = args.epochs or cfg.get("training", {}).get("epochs", 20)
    lr = args.lr or cfg.get("training", {}).get("lr", 1e-4)
    batch_size = args.batch_size or cfg.get("data", {}).get("batch_size", 16)
    save_dir = cfg.get("training", {}).get("save_dir", "experiments/audio_only")
    ckpt_dir = cfg.get("training", {}).get("checkpoint_dir", "ckpts/audio")

    device = torch.device(args.device)
    print(f"=== [Audio NSG] Training on {gen_model} (Seed: {args.seed}, Device: {device}) ===")

    # 1. Datasets & Loaders
    train_dataset = AudioDataset(
        split="train",
        generation_model=gen_model,
    )
    val_dataset = AudioDataset(
        split="val",
        generation_model=gen_model,
    )

    paired_train = PairedAudioDataset(train_dataset)
    train_loader = DataLoader(paired_train, batch_size=batch_size, shuffle=True, drop_last=False)

    # 2. Models
    encoder = AudioNSGEncoder(
        feature_dim=256,
        pooling_type="mean",
    ).to(device)

    mmd_head = DeepMMD(
        in_dim=256,
        hidden_dim=128,
        out_dim=64,
        sigmas=[0.1, 0.5, 1.0, 2.0, 5.0],
        lambda_reg=0.01,
    ).to(device)

    params = list(encoder.parameters()) + list(mmd_head.parameters())
    optimizer = optim.AdamW(params, lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    best_mmd = -1.0

    # 3. Training Loop
    for epoch in range(1, epochs + 1):
        encoder.train()
        mmd_head.train()
        total_loss = 0.0
        total_mmd = 0.0

        for real_mel, fake_mel in train_loader:
            real_mel = real_mel.to(device)
            fake_mel = fake_mel.to(device)

            # Extract pooled audio NSG features
            _, real_feat = encoder(real_mel)
            _, fake_feat = encoder(fake_mel)

            optimizer.zero_grad()
            loss, mmd_val = mmd_head(real_feat, fake_feat)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_mmd += mmd_val.item()

        scheduler.step()
        avg_loss = total_loss / max(1, len(train_loader))
        avg_mmd = total_mmd / max(1, len(train_loader))

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:03d}/{epochs:03d}] Loss: {avg_loss:.6f} | MMD(Real, Fake): {avg_mmd:.6f}")

        if avg_mmd > best_mmd:
            best_mmd = avg_mmd
            ckpt_path = os.path.join(ckpt_dir, f"audio_nsg_{gen_model}_best.pth")
            save_checkpoint(
                {
                    "epoch": epoch,
                    "encoder_state_dict": encoder.state_dict(),
                    "mmd_state_dict": mmd_head.state_dict(),
                    "best_mmd": best_mmd,
                    "generation_model": gen_model,
                },
                save_dir=ckpt_dir,
                filename=f"audio_nsg_{gen_model}_best.pth",
            )

    # 4. Initialize reference bank with real training features
    encoder.eval()
    mmd_head.eval()
    real_mels = torch.stack(
        [train_dataset[i][0] for i in range(len(train_dataset)) if train_dataset.labels[i] == 0]
    ).to(device)
    with torch.no_grad():
        _, real_feats = encoder(real_mels)
        mmd_head.update_real_bank(real_feats)

    # 5. Validation Evaluation
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    all_scores, all_labels = [], []
    with torch.no_grad():
        for mel, label in val_loader:
            mel = mel.to(device)
            _, feat = encoder(mel)
            scores = mmd_head.score_sample(feat)
            all_scores.extend(scores.cpu().numpy().tolist())
            all_labels.extend(label.numpy().tolist())

    metrics = evaluate_detection(np.array(all_labels), np.array(all_scores))
    print_metrics_summary(metrics, title=f"Audio NSG Validation ({gen_model})")

    # Save final model state with real bank
    final_path = os.path.join(save_dir, f"audio_mmd_seed{args.seed}_final.pth")
    ckpt_path = os.path.join(ckpt_dir, f"audio_nsg_{gen_model}_best.pth")
    seed_ckpt_path = os.path.join(ckpt_dir, f"audio_nsg_{gen_model}_seed{args.seed}_best.pth")
    save_dict = {
        "encoder_state_dict": encoder.state_dict(),
        "mmd_state_dict": mmd_head.state_dict(),
        "real_bank": mmd_head.real_bank.cpu(),
        "threshold": metrics["threshold"],
        "metrics": metrics,
        "generation_model": gen_model,
        "seed": args.seed,
    }
    torch.save(save_dict, final_path)
    torch.save(save_dict, ckpt_path)
    torch.save(save_dict, seed_ckpt_path)
    print(f"[Audio NSG] Saved final model with real bank to {ckpt_path} and {seed_ckpt_path}")


if __name__ == "__main__":
    main()
