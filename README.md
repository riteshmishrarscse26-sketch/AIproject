# Attack / defense toolkit for your audio-visual deepfake detector

Drop this folder into the project root (next to `run_multimodal.py`).

## Files
| File | Purpose |
|---|---|
| `attacks.py` | FGSM, PGD (video / audio / joint), desync attack, desync+PGD, EOT, hook for a physics-aware penalty, SNR and L-inf metrics |
| `defenses.py` | Gaussian blur, temporal smoothing, audio low-pass, bit-depth reduction (all differentiable), `DefendedModel`, `adv_train_epoch` |
| `repo_adapter.py` | **The only file you edit.** `RealModelWrapper` and `build_real()` are stubs; a toy model is included for testing |
| `eval_attacks.py` | Sweeps attacks x defenses (non-adaptive and adaptive) and writes `results/robustness/adv_sweep.csv` |

## Quick start
```bash
python eval_attacks.py --selftest                       # toy model, checks the code works
# after editing repo_adapter.py:
python eval_attacks.py --model real --out results/robustness/adv_sweep.csv
python eval_attacks.py --model real --coherence-weight 5   # adds the temporal-coherence adaptive term
```

## Hooking up your model (repo_adapter.py)
1. `RealModelWrapper.forward(video[B,T,C,H,W] in [0,1], audio[B,L] in [-1,1]) -> logits[B,2]`.
2. Everything from raw pixels/waveform to logits must be differentiable. If you only load cached
   features from `data/features/*.pt`, attacks cannot reach the pixels/waveform. Run the encoders
   inside the wrapper and load `data/processed/video_frames` and `audio_wav` instead.
3. `build_real()` returns `(model, batches_of_(video, audio, y), sample_rate)`, with label 1 = fake.

## Mapping to your 5 ideas
1. **Adversarial attacks:** `pgd_attack(mode="video" | "audio" | "joint")`. Comparing the three shows whether cross-attention spreads or contains the damage.
2. **Defenses:** `DefendedModel` (smoothing, bit depth) and `adv_train_epoch` (call it from `train_multimodal.py`; keep `steps` at 3-5).
3. **Unseen generators:** run `eval_attacks.py` with the SEINE and Pika checkpoints (`ckpts/*`) via two adapters and compare the CSVs.
4. **Desync attack:** `desync_attack` / `desync_then_pgd`. Keep `--shifts-ms` shorter than your clip.
5. **Proactive defense:** literature section only (AudioSeal, Ruiz et al.). No code here.

## Honest caveats
- Tested only on the toy model (CPU). Nothing here has run against your real checkpoints.
- Default budgets (8/255 video, 0.005 waveform) are common starting points, not tuned for you. The self-test uses larger toy-specific budgets.
- `temporal_coherence_penalty` is a **proxy**. To attack NSG-VD itself, recompute NSG features of the adversarial video inside a custom penalty.
- If your model has an LSTM/GRU, cuDNN may refuse backward in eval mode. Wrap attacks in `torch.backends.cudnn.flags(enabled=False)`.
- Report non-adaptive AND adaptive numbers. A defense that only helps against non-adaptive attacks is not a defense.
# AIproject
