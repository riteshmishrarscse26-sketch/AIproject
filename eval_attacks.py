"""Attack/defense sweep. Writes results/robustness/adv_sweep.csv

    python eval_attacks.py --selftest
    python eval_attacks.py --model real --out results/robustness/adv_sweep.csv
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace

import torch

from attacks import (AttackConfig, desync_attack, desync_then_pgd, linf, pgd_attack,
                     snr_db, temporal_coherence_penalty)
from defenses import DefendedModel
import repo_adapter


def parse_eps(s):
    out = []
    for item in s.split(","):
        v, a = item.split(":")
        num = lambda t: eval(t, {"__builtins__": {}}) if "/" in t else float(t)  # "8/255"
        out.append((num(v), num(a)))
    return out


def make_attacks(args, sr):
    atks = [("clean", None, 0.0, 0.0)]
    for ev, ea in parse_eps(args.eps):
        for mode in ("video", "audio", "joint"):
            atks.append((f"pgd_{mode}", mode, ev, ea))
    for ev, ea in parse_eps(args.eps)[-1:]:
        atks.append(("desync+pgd_joint", "joint", ev, ea))
    atks.append(("desync_only", None, 0.0, 0.0))
    return atks


def craft(name, mode, ev, ea, craft_model, v, a, y, args, sr):
    cfg = AttackConfig(mode=mode or "joint", eps_video=ev, eps_audio=ea, steps=args.steps,
                       penalty_weight=args.coherence_weight)
    pen = temporal_coherence_penalty if args.coherence_weight > 0 else None
    shifts = [float(s) for s in args.shifts_ms.split(",")]
    if name == "clean":
        return v, a
    if name == "desync_only":
        v2, a2, _ = desync_attack(craft_model, v, a, y, shifts, sr)
        return v2, a2
    if name == "desync+pgd_joint":
        return desync_then_pgd(craft_model, v, a, y, shifts, sr, cfg, pen)
    return pgd_attack(craft_model, v, a, y, cfg, pen)


def evaluate(batches, base, eval_model, craft_model, name, mode, ev, ea, args, sr, device):
    n = correct = fake_ok = flipped = 0
    snr_sum = linf_sum = 0.0
    for v, a, y in batches:
        v, a, y = v.to(device), a.to(device), y.to(device)
        with torch.no_grad():
            clean_pred = eval_model(v, a).argmax(1)
        va, aa = craft(name, mode, ev, ea, craft_model, v, a, y, args, sr)
        with torch.no_grad():
            adv_pred = eval_model(va, aa).argmax(1)
        ok = (clean_pred == y) & (y == 1)
        n += y.numel()
        correct += (adv_pred == y).sum().item()
        fake_ok += ok.sum().item()
        flipped += (ok & (adv_pred == 0)).sum().item()
        snr_sum += snr_db(a, aa).clamp(max=120).sum().item()
        linf_sum += linf(v, va).sum().item()
    return dict(acc=correct / n, asr=flipped / max(fake_ok, 1),
                snr_db=snr_sum / n, linf_video=linf_sum / n, n=n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="toy")
    p.add_argument("--eps", default="2/255:0.001,4/255:0.003,8/255:0.005",
                   help="video_eps:audio_eps pairs, comma separated")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--shifts-ms", default="-200,-100,-40,40,100,200")
    p.add_argument("--coherence-weight", type=float, default=0.0,
                   help=">0 adds the temporal-coherence adaptive penalty")
    p.add_argument("--out", default="results/robustness/adv_sweep.csv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:   # toy-specific budgets; use the defaults on your real model
        args.model = "toy"
        args.eps = "2/255:0.001,0.05:0.05,0.1:0.1"
        args.shifts_ms = "-50,-20,20,50"
    device = torch.device(args.device)

    base, batches, sr = repo_adapter.load(args.model, device)
    base.eval()
    defenses = {
        "none": base,
        "blur3+smooth5": DefendedModel(base, video_blur=3, audio_smooth=5).eval(),
        "bits(5,10)": DefendedModel(base, video_bits=5, audio_bits=10).eval(),
    }
    rows = []
    for name, mode, ev, ea in make_attacks(args, sr):
        for dname, dmodel in defenses.items():
            for adaptive in ([False] if dname == "none" else [False, True]):
                craft_model = dmodel if adaptive else base
                r = evaluate(batches, base, dmodel, craft_model, name, mode, ev, ea, args, sr, device)
                rows.append(dict(attack=name, eps_video=round(ev, 5), eps_audio=ea, defense=dname,
                                 adaptive=adaptive, **{k: round(v, 4) if isinstance(v, float) else v
                                                       for k, v in r.items()}))
                print(f"{name:18s} ev={ev:.4f} ea={ea:.4f} {dname:14s} adaptive={adaptive!s:5} "
                      f"acc={r['acc']:.3f} ASR={r['asr']:.3f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out)

    if args.selftest:
        get = lambda atk, d="none", ad=False, e=None: next(
            r for r in rows if r["attack"] == atk and r["defense"] == d and r["adaptive"] == ad
            and (e is None or abs(r["eps_video"] - e) < 1e-4))
        clean = get("clean")["acc"]
        joint = [r for r in rows if r["attack"] == "pgd_joint" and r["defense"] == "none"]
        assert clean > 0.8, f"toy model did not train (clean acc {clean})"
        assert joint[-1]["acc"] < clean - 0.2, "joint PGD at the largest eps should hurt"
        assert joint[-1]["asr"] >= joint[0]["asr"], "ASR should not fall as eps grows"
        print("SELFTEST OK")


if __name__ == "__main__":
    main()
