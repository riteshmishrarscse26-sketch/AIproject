#!/usr/bin/env python3
"""
Robustness sweep for the Multimodal Audio-Visual NSG detector.

Question answered: how much does detection quality fall when the test clips are
degraded the way real-world distribution degrades them (re-compression, low
resolution, blur, noise, codec / bandwidth loss, background noise)?

Method (fixed operating point):
  1. Take the TEST split manifest and make degraded copies of those clips with
     ffmpeg, at 3 severity levels per corruption family (the model is never
     retrained or re-thresholded on corrupted data).
  2. Run your existing extraction scripts on each degraded copy, into a separate
     work directory (your clean data/ folders are never touched).
  3. Score every condition with the trained detector and report, using the
     threshold chosen on the CLEAN test run:
        AUC, accuracy, balanced accuracy, TPR (fakes caught), FPR (reals flagged),
        mean score of real / fake clips, detection rate per FakeAVCeleb category.
  4. Save CSV + JSON + a figure (results/robustness/).

Place this file in  <project>/scripts/robustness_sweep.py  and run from anywhere:

    python scripts/robustness_sweep.py                 # everything
    python scripts/robustness_sweep.py --stage corrupt # only make degraded clips
    python scripts/robustness_sweep.py --stage extract # only extract features
    python scripts/robustness_sweep.py --stage eval    # only score + plot
    python scripts/robustness_sweep.py --only video_h264_crf,audio_noise_snr

Prerequisites: trained checkpoint (ckpts/multimodal_<fusion>_best.pth) and the
clean features for the test split already extracted. ffmpeg + numpy + matplotlib.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Low-level ffmpeg helpers
# --------------------------------------------------------------------------- #


def _ff(args, input_bytes=None):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *map(str, args)]
    try:
        return subprocess.run(cmd, check=True, capture_output=True, input=input_bytes)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"ffmpeg failed: {' '.join(cmd)}\n{e.stderr.decode(errors='ignore')}"
        ) from e


def _probe_size(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    w, h = out.split("x")
    return int(w), int(h)


VENC = ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
CONTROL_CRF = "18"  # every video corruption is re-encoded at this quality first


# --------------------------------------------------------------------------- #
# Corruption functions: f(src, dst, level, seed)
# --------------------------------------------------------------------------- #


def c_control(src, dst, level, seed):
    """Re-encode only. Shows that the re-encode itself is not what hurts."""
    _ff(["-i", src, *VENC, "-crf", CONTROL_CRF, "-c:a", "copy", dst])


def c_h264(src, dst, level, seed):
    _ff(["-i", src, *VENC, "-crf", level, "-c:a", "copy", dst])


def c_downscale(src, dst, level, seed):
    f = int(level)
    w, h = _probe_size(src)
    vf = (f"scale=trunc(iw/{f}/2)*2:trunc(ih/{f}/2)*2:flags=bilinear,"
          f"scale={w}:{h}:flags=bilinear")
    _ff(["-i", src, "-vf", vf, *VENC, "-crf", CONTROL_CRF, "-c:a", "copy", dst])


def c_blur(src, dst, level, seed):
    _ff(["-i", src, "-vf", f"gblur=sigma={level}", *VENC, "-crf", CONTROL_CRF,
         "-c:a", "copy", dst])


def c_vnoise(src, dst, level, seed):
    _ff(["-i", src, "-vf", f"noise=alls={level}:allf=t+u", *VENC, "-crf",
         CONTROL_CRF, "-c:a", "copy", dst])


def c_mp3(src, dst, level, seed):
    """Audio -> MP3 at `level` kbps -> back into the clip. Video stream copied."""
    with tempfile.TemporaryDirectory() as td:
        mp3 = os.path.join(td, "a.mp3")
        _ff(["-i", src, "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "libmp3lame", "-b:a", f"{level}k", mp3])
        _ff(["-i", src, "-i", mp3, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
             "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "128k",
             "-shortest", dst])


def c_bandlimit(src, dst, level, seed):
    """Telephone-style bandwidth loss: resample down to `level` Hz and back."""
    _ff(["-i", src, "-af", f"aresample={level},aresample=16000", "-c:v", "copy",
         "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "128k", dst])


def c_anoise(src, dst, level, seed):
    """Additive white Gaussian noise at an exact SNR (dB)."""
    snr = float(level)
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", src, "-vn", "-ac", "1", "-ar",
         "16000", "-f", "f32le", "-"], check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).copy()
    p = float(np.mean(x ** 2)) if x.size else 0.0
    if p > 0:
        rng = np.random.default_rng(seed)
        x = x + rng.standard_normal(x.size).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
        x = np.clip(x, -1.0, 1.0)
    _ff(["-i", src, "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "pipe:0",
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a",
         "128k", "-shortest", dst], input_bytes=x.astype(np.float32).tobytes())


# name, modality, x-axis label, levels (mild -> severe), function
CORRUPTIONS = [
    ("reencode_control", "video", "control", ["crf18"], c_control),
    ("video_h264_crf", "video", "H.264 CRF (higher = worse)", ["28", "35", "42"], c_h264),
    ("video_downscale", "video", "downscale factor", ["2", "4", "8"], c_downscale),
    ("video_blur", "video", "Gaussian blur sigma", ["1", "2", "4"], c_blur),
    ("video_noise", "video", "noise strength", ["10", "25", "50"], c_vnoise),
    ("audio_mp3_kbps", "audio", "MP3 bitrate (kbps, lower = worse)", ["32", "16", "8"], c_mp3),
    ("audio_bandlimit_hz", "audio", "sample rate (Hz, lower = worse)", ["8000", "4000", "2000"], c_bandlimit),
    ("audio_noise_snr", "audio", "SNR (dB, lower = worse)", ["20", "10", "0"], c_anoise),
]


def selected(only):
    if not only:
        return CORRUPTIONS
    names = {n.strip() for n in only.split(",") if n.strip()}
    unknown = names - {c[0] for c in CORRUPTIONS}
    if unknown:
        sys.exit(f"Unknown corruption(s): {sorted(unknown)}. "
                 f"Available: {[c[0] for c in CORRUPTIONS]}")
    return [c for c in CORRUPTIONS if c[0] in names]


# --------------------------------------------------------------------------- #
# Stage 1: make degraded clips
# --------------------------------------------------------------------------- #


def read_test_rel_paths(split_dir):
    path = Path(split_dir) / "test.csv"
    if not path.exists():
        sys.exit(f"[Robustness] {path} not found. Run scripts/prepare_fakeavceleb.py first.")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "rel_path" not in rows[0]:
        sys.exit(f"[Robustness] {path} has no 'rel_path' column.")
    return [r["rel_path"] for r in rows]


def cond_dir(work_dir, name, level):
    return Path(work_dir) / f"{name}_{level}"


def stage_corrupt(args):
    rels = read_test_rel_paths(args.split_dir)
    root = Path(args.dataset_root)
    total = 0
    for name, _, _, levels, fn in selected(args.only):
        for level in levels:
            out_root = cond_dir(args.work_dir, name, level) / "clips"
            for rel in rels:
                src, dst = root / rel, out_root / rel
                if not src.exists():
                    sys.exit(f"[Robustness] Source clip missing: {src}")
                if dst.exists() and not args.force:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                seed = args.seed + zlib.crc32(f"{name}{level}{rel}".encode())
                fn(str(src), str(dst), level, seed)
                total += 1
            print(f"[Corrupt] {name} @ {level}: {len(rels)} clips -> {out_root}")
    print(f"[Corrupt] Done ({total} clips written, rest reused).")


# --------------------------------------------------------------------------- #
# Stage 2: run YOUR extraction scripts on each degraded copy
# --------------------------------------------------------------------------- #

IN_FLAGS = ["--input_dir", "--input", "--in_dir", "--video_dir", "--frames_dir",
            "--audio_dir", "--wav_dir", "--data_dir"]
OUT_FLAGS = ["--output_dir", "--out_dir", "--output", "--save_dir"]


def _pick_flag(script, candidates):
    help_txt = subprocess.run([sys.executable, str(script), "--help"], capture_output=True,
                              text=True, cwd=ROOT).stdout
    for c in candidates:
        if re.search(rf"(^|\s|,|\[){re.escape(c)}(\s|,|=|\]|$)", help_txt):
            return c, help_txt
    return None, help_txt


def _find_flags(script):
    """Return (input_flag, output_flag, help_text); None where not identifiable."""
    out_flag, help_txt = _pick_flag(script, OUT_FLAGS)
    in_flag, _ = _pick_flag(script, IN_FLAGS)
    if in_flag is None:
        # e.g. --video_frames_dir / --audio_wav_dir: accept it only if it is the ONE
        # directory flag that is not the output flag, so we never guess between two.
        dir_flags = {f for f in re.findall(r"--[A-Za-z0-9_-]*_dir\b", help_txt)}
        dir_flags.discard(out_flag)
        if len(dir_flags) == 1:
            in_flag = dir_flags.pop()
    return in_flag, out_flag, help_txt


def _run_extractor(script_name, in_dir, out_dir):
    script = ROOT / "scripts" / script_name
    in_flag, out_flag, help_txt = _find_flags(script)
    if not in_flag or not out_flag:
        # Refuse to guess: a wrong guess would silently re-extract CLEAN data and
        # make every corruption look harmless.
        sys.exit(f"[Robustness] Cannot find input/output flags for {script_name}.\n"
                 f"Its --help says:\n{help_txt}\n"
                 f"Edit IN_FLAGS / OUT_FLAGS at the top of this file to match.")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(script), in_flag, str(in_dir), out_flag, str(out_dir)]
    print("[Extract] " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def stage_extract(args):
    n_expected = len(read_test_rel_paths(args.split_dir))
    for name, _, _, levels, _ in selected(args.only):
        for level in levels:
            base = cond_dir(args.work_dir, name, level)
            feat_v, feat_a = base / "features" / "video", base / "features" / "audio"
            if (not args.force and feat_v.exists() and feat_a.exists()
                    and len(list(feat_v.glob("*.pt"))) >= n_expected
                    and len(list(feat_a.glob("*.pt"))) >= n_expected):
                print(f"[Extract] {name}_{level}: features already present, skipping.")
                continue
            clips = base / "clips"
            _run_extractor("extract_video.py", clips, base / "processed" / "video_frames")
            _run_extractor("extract_audio.py", clips, base / "processed" / "audio_wav")
            _run_extractor("extract_video_features.py", base / "processed" / "video_frames", feat_v)
            _run_extractor("extract_audio_features.py", base / "processed" / "audio_wav", feat_a)


# --------------------------------------------------------------------------- #
# Metrics (pure numpy, no sklearn dependency)
# --------------------------------------------------------------------------- #


def auc_score(labels, scores):
    """Mann-Whitney AUC with average ranks for ties. NaN if one class is missing."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[labels == 1].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def compute_metrics(labels, scores, threshold, cats=None, cat_names=None):
    labels, scores = np.asarray(labels).astype(int), np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (labels == 1)))
    tn = int(np.sum((pred == 0) & (labels == 0)))
    fp = int(np.sum((pred == 1) & (labels == 0)))
    fn = int(np.sum((pred == 0) & (labels == 1)))
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    m = {
        "n": int(len(labels)),
        "auc": auc_score(labels, scores),
        "accuracy": (tp + tn) / max(len(labels), 1),
        "balanced_accuracy": float(np.nanmean([tpr, tnr])),
        "tpr": tpr,
        "fpr": 1 - tnr if tnr == tnr else float("nan"),
        "mean_score_real": float(scores[labels == 0].mean()) if np.any(labels == 0) else float("nan"),
        "mean_score_fake": float(scores[labels == 1].mean()) if np.any(labels == 1) else float("nan"),
    }
    if cats is not None and cat_names is not None:
        cats = np.asarray(cats)
        m["detection_rate_by_category"] = {
            cat_names[c]: float(np.mean(pred[cats == c])) for c in np.unique(cats)
            if c < len(cat_names)
        }
    return m


# --------------------------------------------------------------------------- #
# Stage 3: score every condition with the trained detector
# --------------------------------------------------------------------------- #


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_eval(args):
    import torch
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(ROOT))
    from data.multimodal_dataset.fakeavceleb_dataset import FakeAVCelebDataset
    from data.multimodal_dataset.multimodal_dataset import MultimodalDataset
    from models.multimodal.joint_mmd import JointMultimodalMMDDetector
    from utils.metrics import evaluate_detection

    device = torch.device(args.device)
    ckpt = args.checkpoint or f"ckpts/multimodal_{args.fusion_type}_best.pth"
    if not os.path.exists(ckpt):
        sys.exit(f"[Robustness] Checkpoint {ckpt} not found. Train first: "
                 f"python train_multimodal.py --fusion_type {args.fusion_type}")

    detector = JointMultimodalMMDDetector(
        video_dim=256, audio_dim=256, joint_dim=256, projection_dim=64,
        fusion_type=args.fusion_type).to(device)
    state = torch.load(ckpt, map_location=device)
    if "model_state_dict" in state:
        detector.load_state_dict(state["model_state_dict"], strict=False)
    if state.get("real_bank") is not None:
        detector.deep_mmd.real_bank = state["real_bank"].to(device)
    ckpt_threshold = state.get("threshold", None)
    detector.eval()

    def score_condition(video_dir, audio_dir):
        raw = FakeAVCelebDataset(split="test", split_dir=args.split_dir,
                                 dataset_root=args.dataset_root,
                                 video_feat_dir=str(video_dir), audio_feat_dir=str(audio_dir),
                                 seed=args.seed)
        loader = DataLoader(MultimodalDataset(raw, target_temporal_steps=16),
                            batch_size=16, shuffle=False)
        sc, lb, ct, ids = [], [], [], []
        with torch.no_grad():
            for v, a, y, c, sid in loader:
                s = detector.score_sample(v.to(device), a.to(device))
                sc += s.cpu().numpy().tolist()
                lb += y.numpy().tolist()
                ct += c.numpy().tolist()
                ids += list(sid)
        return dict(zip(ids, zip(sc, lb, ct)))

    cat_names = list(FakeAVCelebDataset.CATEGORIES)

    # ---- clean run fixes the operating point ----
    clean = score_condition("data/features/video", "data/features/audio")
    ids0 = sorted(clean)
    s0 = np.array([clean[i][0] for i in ids0])
    y0 = np.array([clean[i][1] for i in ids0])
    thr = evaluate_detection(y0, s0, threshold=ckpt_threshold)["threshold"]
    print(f"[Robustness] Clean test set: {len(ids0)} clips, operating threshold = {thr:.6f}")

    rows, full = [], {"threshold": float(thr), "fusion_type": args.fusion_type, "conditions": {}}

    def add(name, modality, level, sev, xlabel, res):
        common = [i for i in ids0 if i in res]
        if len(common) != len(ids0):
            print(f"  [warn] {name}@{level}: {len(common)}/{len(ids0)} clips scored; "
                  f"metrics use the common subset.")
        s = np.array([res[i][0] for i in common])
        y = np.array([res[i][1] for i in common])
        c = np.array([res[i][2] for i in common])
        m = compute_metrics(y, s, thr, c, cat_names)
        row = {"corruption": name, "modality": modality, "level": level, "severity": sev,
               "xlabel": xlabel, **{k: v for k, v in m.items() if k != "detection_rate_by_category"}}
        rows.append(row)
        full["conditions"][f"{name}@{level}"] = {**row, "detection_rate_by_category":
                                                 m.get("detection_rate_by_category", {})}
        print(f"  {name:20s} @ {level:>6s} | AUC {m['auc']:.3f} | acc {m['accuracy']:.3f} "
              f"| TPR {m['tpr']:.3f} | FPR {m['fpr']:.3f}")

    add("clean", "-", "clean", 0, "", clean)

    # ---- degraded runs ----
    clean_hash = {}
    for name, modality, xlabel, levels, _ in selected(args.only):
        for sev, level in enumerate(levels, start=1):
            base = cond_dir(args.work_dir, name, level)
            vdir, adir = base / "features" / "video", base / "features" / "audio"
            if not vdir.exists() or not adir.exists():
                print(f"  [skip] {name}@{level}: features not found (run --stage extract).")
                continue
            res = score_condition(vdir, adir)
            # Guard: the corrupted modality's features must differ from the clean ones,
            # otherwise the extractor re-read clean inputs and the result is meaningless.
            if modality in ("video", "audio") and name != "reencode_control":
                key = "video" if modality == "video" else "audio"
                probe = ids0[0]
                a = Path("data/features") / key / f"{probe}.pt"
                b = base / "features" / key / f"{probe}.pt"
                if a.exists() and b.exists() and _sha(a) == _sha(b):
                    print(f"  [WARNING] {name}@{level}: {key} features are byte-identical to "
                          f"the clean ones. The corruption had no effect on the features "
                          f"(extraction probably read clean inputs). Do not trust this row.")
            add(name, modality, level, sev, xlabel, res)

    save_results(rows, full, args)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

CSV_COLS = ["corruption", "modality", "level", "severity", "n", "auc", "accuracy",
            "balanced_accuracy", "tpr", "fpr", "mean_score_real", "mean_score_fake"]


def save_results(rows, full, args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"robustness_{args.fusion_type}"
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(out / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2, default=float)
    plot_results(rows, out / f"{stem}.png")
    print(f"[Robustness] Saved {out / (stem + '.csv')}, .json and .png")


def plot_results(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e5e4e0", "#fcfcfb"
    C_AUC, C_ACC = "#2a78d6", "#eb6834"  # categorical slots 1-2

    clean = next((r for r in rows if r["corruption"] == "clean"), None)
    groups = []
    for name, _, xlabel, levels, _ in CORRUPTIONS:
        pts = sorted([r for r in rows if r["corruption"] == name], key=lambda r: r["severity"])
        if len(pts) >= 2 and clean is not None:
            groups.append((name, xlabel, [clean] + pts))
    if not groups:
        print("[Robustness] Nothing to plot (no multi-level corruption results).")
        return

    ncol = min(4, len(groups))
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.9 * nrow + 0.7),
                             squeeze=False, facecolor=SURF)
    for ax in axes.ravel():
        ax.set_visible(False)
    for ax, (name, xlabel, pts) in zip(axes.ravel(), groups):
        ax.set_visible(True)
        ax.set_facecolor(SURF)
        x = np.arange(len(pts))
        auc = [p["auc"] for p in pts]
        acc = [p["accuracy"] for p in pts]
        ax.plot(x, auc, color=C_AUC, lw=2, marker="o", ms=6, mec=SURF, mew=1.5)
        ax.plot(x, acc, color=C_ACC, lw=2, marker="o", ms=6, mec=SURF, mew=1.5)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.3, len(pts) - 1 + 0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(["clean"] + [p["level"] for p in pts[1:]], fontsize=8, color=INK2)
        ax.set_xlabel(xlabel, fontsize=8, color=INK2)
        ax.tick_params(axis="y", labelsize=8, labelcolor=INK2, length=0)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_title(name.replace("_", " "), fontsize=9, color=INK, loc="left")
        # direct labels at the last point (offset so equal values do not collide)
        a_up = auc[-1] >= acc[-1]
        ax.annotate("AUC", (x[-1], auc[-1]), xytext=(6, 5 if a_up else -9),
                    textcoords="offset points", fontsize=8, color=INK2)
        ax.annotate("Acc", (x[-1], acc[-1]), xytext=(6, -9 if a_up else 5),
                    textcoords="offset points", fontsize=8, color=INK2)

    handles = [plt.Line2D([0], [0], color=C_AUC, lw=2, marker="o", ms=6, label="AUC"),
               plt.Line2D([0], [0], color=C_ACC, lw=2, marker="o", ms=6,
                          label="Accuracy at the clean-test threshold")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.suptitle("Robustness of the multimodal detector under degradation",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=160, facecolor=SURF)
    plt.close(fig)


# --------------------------------------------------------------------------- #


def parse_args():
    p = argparse.ArgumentParser(description="Robustness sweep for the multimodal NSG detector")
    p.add_argument("--stage", choices=["all", "corrupt", "extract", "eval"], default="all")
    p.add_argument("--only", type=str, default=None, help="comma list of corruption names")
    p.add_argument("--fusion_type", type=str, default="cross_attention")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--dataset_root", type=str, default="data/FakeAVCeleb")
    p.add_argument("--split_dir", type=str, default="data/multimodal_dataset/splits")
    p.add_argument("--work_dir", type=str, default="data/robustness")
    p.add_argument("--output_dir", type=str, default="results/robustness")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="redo existing clips / features")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)  # all relative paths are relative to the project root
    if args.stage in ("all", "corrupt", "extract") and shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found. Install it: sudo apt install ffmpeg")
    if args.stage in ("all", "corrupt"):
        stage_corrupt(args)
    if args.stage in ("all", "extract"):
        stage_extract(args)
    if args.stage in ("all", "eval"):
        stage_eval(args)


if __name__ == "__main__":
    main()
