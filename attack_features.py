"""
attack_features.py  -  put in the PROJECT ROOT (next to test_multimodal.py).

Evaluates how robust your multimodal detector is when the cached NSG features are perturbed,
and how much simple defenses help. Produces figures in results/attacks/.

THREAT MODEL (be explicit about this in your report):
  The attacker changes the cached NSG feature tensors (video v: (B,T,256), audio a: (B,T,256))
  and has white-box access to the detection head (fusion + deep-MMD scoring).
  This is a FEATURE-SPACE attack. It is weaker/less realistic than changing pixels or waveform,
  because that would also require back-propagating through the NSG extractors.

Detector semantics (from test_multimodal.py): score_sample(v, a) -> anomaly score,
higher = more fake; predicted fake if score >= threshold.
  - for a fake sample the attacker LOWERS the score (to look real)
  - for a real sample the attacker RAISES the score (false alarm)

Run:   python attack_features.py --fusion_type cross_attention --targets concat
"""
import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.metrics import roc_auc_score
except ImportError:  # AUC is skipped if sklearn is missing
    roc_auc_score = None


# ----------------------------------------------------------------------------- attacks
def pgd(det, v, a, y, eps_v, eps_a, steps=10, attack_v=True, attack_a=True):
    """L-inf PGD on feature tensors. `det` only needs a score_sample(v, a) method."""
    sign = 1.0 - 2.0 * (y == 1).float()  # real: +1 (raise score), fake: -1 (lower score)
    v0, a0 = v.detach(), a.detach()
    va, aa = v0.clone(), a0.clone()
    if attack_v:
        va = va + torch.empty_like(va).uniform_(-eps_v, eps_v)
    if attack_a:
        aa = aa + torch.empty_like(aa).uniform_(-eps_a, eps_a)
    for _ in range(steps):
        if attack_v:
            va.requires_grad_(True)
        if attack_a:
            aa.requires_grad_(True)
        obj = (sign * det.score_sample(va, aa)).sum()
        if not obj.requires_grad:
            raise RuntimeError(
                "score_sample() is not differentiable (no gradient reaches the features). "
                "It may use torch.no_grad() or .detach() internally - send me models/multimodal/joint_mmd.py "
                "and models/deep_mmd.py and I will adapt the attack."
            )
        inputs = ([va] if attack_v else []) + ([aa] if attack_a else [])
        grads = iter(torch.autograd.grad(obj, inputs))
        if attack_v:
            va = v0 + (va.detach() + (eps_v / 4) * next(grads).sign() - v0).clamp(-eps_v, eps_v)
        if attack_a:
            aa = a0 + (aa.detach() + (eps_a / 4) * next(grads).sign() - a0).clamp(-eps_a, eps_a)
    return va.detach(), aa.detach()


def random_noise(v, a, eps_v, eps_a):
    """Control: random +/-eps noise of the same size as the attack."""
    return (v + eps_v * torch.sign(torch.randn_like(v)), a + eps_a * torch.sign(torch.randn_like(a)))


class SmoothedDetector:
    """Defense: average the score over noisy copies of the features (randomised smoothing)."""

    def __init__(self, det, sigma_v, sigma_a, n=8):
        self.det, self.sv, self.sa, self.n = det, sigma_v, sigma_a, n

    def score_sample(self, v, a):
        return torch.stack([
            self.det.score_sample(v + self.sv * torch.randn_like(v), a + self.sa * torch.randn_like(a))
            for _ in range(self.n)
        ]).mean(0)


# ----------------------------------------------------------------------------- helpers
def batched_scores(det, V, A, bs=16, grad=False):
    out = []
    for i in range(0, len(V), bs):
        with torch.set_grad_enabled(grad):
            out.append(det.score_sample(V[i:i + bs], A[i:i + bs]).detach().cpu())
    return torch.cat(out).numpy()


def craft(det, V, A, Y, eps_v, eps_a, mode, steps, bs=16):
    Vo, Ao = [], []
    for i in range(0, len(V), bs):
        v, a, y = V[i:i + bs], A[i:i + bs], Y[i:i + bs]
        if mode == "random":
            va, aa = random_noise(v, a, eps_v, eps_a)
        elif mode == "video":
            va, aa = pgd(det, v, a, y, eps_v, eps_a, steps, True, False)
        elif mode == "audio":
            va, aa = pgd(det, v, a, y, eps_v, eps_a, steps, False, True)
        elif mode == "joint":
            va, aa = pgd(det, v, a, y, eps_v, eps_a, steps, True, True)
        else:
            raise ValueError(mode)
        Vo.append(va); Ao.append(aa)
    return torch.cat(Vo), torch.cat(Ao)


def metrics_at(scores, labels, th):
    pred = (scores >= th).astype(int)
    out = {"acc": float((pred == labels).mean())}
    fake = labels == 1
    out["fake_detect_rate"] = float((scores[fake] >= th).mean()) if fake.any() else float("nan")
    if roc_auc_score is not None and len(np.unique(labels)) == 2:
        out["auc"] = float(roc_auc_score(labels, scores))
    return out


def load_detector(fusion_type, ckpt_path, device):
    from models.multimodal.joint_mmd import JointMultimodalMMDDetector
    det = JointMultimodalMMDDetector(video_dim=256, audio_dim=256, joint_dim=256,
                                     projection_dim=64, fusion_type=fusion_type).to(device)
    state = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in state:
        det.load_state_dict(state["model_state_dict"], strict=False)
    if "real_bank" in state and state["real_bank"] is not None:
        det.deep_mmd.real_bank = state["real_bank"].to(device)
    det.eval()
    return det, state.get("threshold", None)


def pick_threshold(scores, labels, ckpt_threshold):
    from utils.metrics import evaluate_detection
    return float(evaluate_detection(labels, scores, threshold=ckpt_threshold)["threshold"])


# ----------------------------------------------------------------------------- plots
def make_figures(R, out):
    B = R["budgets"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, lab, st in [("random", "Random noise (control)", "k:"), ("audio", "Audio-feature attack", "o-"),
                         ("video", "Video-feature attack", "s-"), ("joint", "Joint attack", "^-")]:
        ax[0].plot(B, [m["acc"] * 100 for m in R["sweep"][key]], st, label=lab)
        if "auc" in R["sweep"][key][0]:
            ax[1].plot(B, [m["auc"] for m in R["sweep"][key]], st, label=lab)
    ax[0].axhline(R["clean"]["acc"] * 100, color="gray", ls="--", label="Clean")
    ax[0].set_ylabel("Accuracy (%)"); ax[0].set_ylim(0, 105)
    if "auc" in R["clean"]:
        ax[1].axhline(R["clean"]["auc"], color="gray", ls="--", label="Clean")
        ax[1].set_ylabel("AUC"); ax[1].set_ylim(0, 1.05)
    for x in ax:
        x.set_xlabel("Attack budget (fraction of feature std)"); x.set_xscale("log"); x.grid(alpha=.3); x.legend(fontsize=8)
    fig.suptitle(f"Detector under feature-space attack (N={R['n_samples']} test samples)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_accuracy_vs_budget.png"), dpi=160); plt.close(fig)

    s = R["scores_focus"]
    labels = np.array(s["labels"]); fake = labels == 1
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(min(min(s["clean"]), min(s["joint"])), max(max(s["clean"]), max(s["joint"])), 30)
    ax.hist(np.array(s["clean"])[fake], bins, alpha=.6, label="Fake - clean")
    ax.hist(np.array(s["joint"])[fake], bins, alpha=.6, color="C3", label="Fake - attacked")
    ax.hist(np.array(s["clean"])[~fake], bins, alpha=.6, color="C2", label="Real - clean")
    ax.axvline(R["threshold"], color="k", ls="--", label="Decision threshold")
    ax.set_xlabel("Anomaly score (higher = more fake)"); ax.set_ylabel("Count")
    ax.set_title(f"Attack pushes fake scores below the threshold (budget {R['focus_budget']})")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_score_shift.png"), dpi=160); plt.close(fig)

    if R.get("transfer"):
        names = list(R["transfer"].keys())
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(np.arange(len(names)) - .2, [R["transfer"][n]["clean_acc"] * 100 for n in names], .4, label="Clean")
        ax.bar(np.arange(len(names)) + .2, [R["transfer"][n]["attacked_acc"] * 100 for n in names], .4, color="C3",
               label="Attacked (crafted on source)")
        ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names); ax.set_ylim(0, 105)
        ax.set_ylabel("Accuracy (%)"); ax.legend(); ax.grid(axis="y", alpha=.3)
        ax.set_title("Does an attack on one model fool another? (transfer)")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_transfer.png"), dpi=160); plt.close(fig)

    d = R["defense"]
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(d.keys())
    ax.bar(np.arange(len(names)) - .2, [d[n]["clean_acc"] * 100 for n in names], .4, label="Clean")
    ax.bar(np.arange(len(names)) + .2, [d[n]["attacked_acc"] * 100 for n in names], .4, color="C3",
           label="Under adaptive attack")
    ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names); ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)"); ax.legend(); ax.grid(axis="y", alpha=.3)
    ax.set_title("Defense vs. an attacker who knows the defense")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_defense.png"), dpi=160); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fusion_type", default="cross_attention")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--targets", nargs="*", default=["concat"], help="other fusion types for the transfer test")
    p.add_argument("--budgets", nargs="*", type=float, default=[0.01, 0.03, 0.1, 0.3])
    p.add_argument("--focus_budget", type=float, default=0.1)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output_dir", default="results/attacks")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    from torch.utils.data import DataLoader
    from data.multimodal_dataset.fakeavceleb_dataset import FakeAVCelebDataset
    from data.multimodal_dataset.multimodal_dataset import MultimodalDataset
    loader = DataLoader(MultimodalDataset(FakeAVCelebDataset(split="test"), target_temporal_steps=16),
                        batch_size=16, shuffle=False)
    Vs, As, Ys = [], [], []
    for v, a, y, _, _ in loader:
        Vs.append(v); As.append(a); Ys.append(y)
    V, A, Y = torch.cat(Vs).to(dev), torch.cat(As).to(dev), torch.cat(Ys).to(dev)
    labels = Y.cpu().numpy()
    print(f"Test samples: {len(Y)} (fake={int((Y == 1).sum())}, real={int((Y == 0).sum())})")
    if len(Y) < 200:
        print("WARNING: very small test set - treat results as illustrative only.")
    v_std, a_std = V.std().item(), A.std().item()

    ckpt = args.checkpoint or f"ckpts/multimodal_{args.fusion_type}_best.pth"
    det, ckpt_th = load_detector(args.fusion_type, ckpt, dev)
    clean_scores = batched_scores(det, V, A)
    th = pick_threshold(clean_scores, labels, ckpt_th)
    clean = metrics_at(clean_scores, labels, th)
    print("clean:", clean, "threshold:", round(th, 4))

    R = {"n_samples": int(len(Y)), "budgets": args.budgets, "clean": clean, "threshold": th,
         "focus_budget": args.focus_budget, "sweep": {}, "note": "Feature-space attack, small-sample run"}
    for mode in ["random", "audio", "video", "joint"]:
        R["sweep"][mode] = []
        for b in args.budgets:
            Va, Aa = craft(det, V, A, Y, b * v_std, b * a_std, mode, args.steps)
            m = metrics_at(batched_scores(det, Va, Aa), labels, th)
            R["sweep"][mode].append(m)
            print(f"{mode:6s} budget={b:<5} {m}")

    # focus budget: score shift + transfer + defense
    eps_v, eps_a = args.focus_budget * v_std, args.focus_budget * a_std
    Vj, Aj = craft(det, V, A, Y, eps_v, eps_a, "joint", args.steps)
    R["scores_focus"] = {"labels": labels.tolist(), "clean": clean_scores.tolist(),
                         "joint": batched_scores(det, Vj, Aj).tolist()}

    R["transfer"] = {f"{args.fusion_type} (source)": {"clean_acc": clean["acc"],
                     "attacked_acc": metrics_at(np.array(R["scores_focus"]["joint"]), labels, th)["acc"]}}
    for ft in args.targets:
        tp = f"ckpts/multimodal_{ft}_best.pth"
        if not os.path.exists(tp):
            print(f"skip transfer target '{ft}': {tp} not found"); continue
        tdet, tth = load_detector(ft, tp, dev)
        cs = batched_scores(tdet, V, A)
        tt = pick_threshold(cs, labels, tth)
        R["transfer"][f"{ft} (transfer)"] = {
            "clean_acc": metrics_at(cs, labels, tt)["acc"],
            "attacked_acc": metrics_at(batched_scores(tdet, Vj, Aj), labels, tt)["acc"]}

    sm = SmoothedDetector(det, 0.05 * v_std, 0.05 * a_std, n=8)
    sm_clean = batched_scores(sm, V, A)
    sm_th = pick_threshold(sm_clean, labels, None)
    Vs_, As_ = craft(sm, V, A, Y, eps_v, eps_a, "joint", args.steps)  # attack THROUGH the defense
    R["defense"] = {
        "No defense": {"clean_acc": clean["acc"], "attacked_acc": metrics_at(np.array(R["scores_focus"]["joint"]), labels, th)["acc"]},
        "Feature smoothing": {"clean_acc": metrics_at(sm_clean, labels, sm_th)["acc"],
                              "attacked_acc": metrics_at(batched_scores(sm, Vs_, As_), labels, sm_th)["acc"]},
    }
    print("transfer:", R["transfer"]); print("defense:", R["defense"])

    json.dump(R, open(os.path.join(args.output_dir, "attack_features_results.json"), "w"), indent=2)
    make_figures(R, args.output_dir)
    print("Saved results and figures to", args.output_dir)


if __name__ == "__main__":
    main()
