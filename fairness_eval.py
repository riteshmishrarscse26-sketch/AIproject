"""Per-group fairness evaluation (slide 7 of the deck).

Reads the per-sample prediction CSVs that test_multimodal.py writes
(results/multimodal/predictions_multimodal_<fusion>_seed<N>.csv) and the test split
manifest. Race and gender come from the folder layout in `rel_path`:
    <Category>/<Race>/<men|women>/<idXXXXX>/<file>.mp4

Metrics (positive class = fake): DPD, EOD, EODds, WGA per attribute.
    python fairness_eval.py --fusion_type concat cross_attention --seeds 42 1337 2024
Outputs in results/fairness/: group_table.csv, gap_table.csv, fig_group_metrics.png,
fig_gap_comparison.png and per-seed JSON files.
"""
import argparse
import csv
import json
import os

import numpy as np

EXCLUDED_IDS = {"id00020", "id00018"}


def parse_groups(rel_path):
    parts = rel_path.replace("\\", "/").split("/")
    if len(parts) < 4:
        return None, None
    race, gender = parts[1], parts[2].lower()
    gender = {"men": "men", "man": "men", "male": "men",
              "women": "women", "woman": "women", "female": "women"}.get(gender, gender)
    return race, gender


def load_split(split_csv):
    info = {}
    with open(split_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            race, gender = parse_groups(row.get("rel_path", ""))
            info[row["sample_id"]] = {"race": race, "gender": gender,
                                      "subject_id": row.get("subject_id", "").lower()}
    return info


def load_predictions(pred_csv):
    rows = []
    with open(pred_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"sample_id": r["sample_id"],
                         "y": int(r["ground_truth"]),
                         "pred": int(r["predicted_label"]),
                         "score": float(r["predicted_score"])})
    return rows


def group_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    n = len(y)
    n_real, n_fake = int((y == 0).sum()), int((y == 1).sum())
    return {"n": n, "n_real": n_real, "n_fake": n_fake,
            "accuracy": float((y == pred).mean()) if n else float("nan"),
            "positive_rate": float((pred == 1).mean()) if n else float("nan"),
            "tpr": float((pred[y == 1] == 1).mean()) if n_fake else float("nan"),
            "fpr": float((pred[y == 0] == 1).mean()) if n_real else float("nan")}


def gap(values):
    v = [x for x in values if not np.isnan(x)]
    return float(max(v) - min(v)) if len(v) >= 2 else float("nan")


def attribute_report(rows, info, attr):
    buckets = {}
    skipped = 0
    for r in rows:
        meta = info.get(r["sample_id"])
        if meta is None or meta[attr] is None or meta["subject_id"] in EXCLUDED_IDS:
            skipped += 1
            continue
        buckets.setdefault(meta[attr], {"y": [], "pred": []})
        buckets[meta[attr]]["y"].append(r["y"])
        buckets[meta[attr]]["pred"].append(r["pred"])
    groups = {g: group_metrics(b["y"], b["pred"]) for g, b in sorted(buckets.items())}
    tprs = [m["tpr"] for m in groups.values()]
    fprs = [m["fpr"] for m in groups.values()]
    tpr_gap, fpr_gap = gap(tprs), gap(fprs)
    return {"groups": groups, "skipped": skipped,
            "DPD": gap([m["positive_rate"] for m in groups.values()]),
            "EOD": tpr_gap, "FPR_gap": fpr_gap,
            "EODds": float(np.nanmax([tpr_gap, fpr_gap])) if not (np.isnan(tpr_gap) and np.isnan(fpr_gap)) else float("nan"),
            "WGA": float(np.nanmin([m["accuracy"] for m in groups.values()])) if groups else float("nan")}


def print_report(title, rep):
    print(f"\n--- {title} ---")
    print(f"{'group':<24}{'n':>5}{'real':>6}{'fake':>6}{'acc':>8}{'TPR':>8}{'FPR':>8}{'P(fake)':>9}")
    for g, m in rep["groups"].items():
        flag = "  (n<30: unreliable)" if m["n"] < 30 else ""
        print(f"{g:<24}{m['n']:>5}{m['n_real']:>6}{m['n_fake']:>6}{m['accuracy']:>8.3f}"
              f"{m['tpr']:>8.3f}{m['fpr']:>8.3f}{m['positive_rate']:>9.3f}{flag}")
    print(f"DPD={rep['DPD']:.3f}  EOD={rep['EOD']:.3f}  EODds={rep['EODds']:.3f}  "
          f"WGA={rep['WGA']:.3f}   (excluded/unmatched rows: {rep['skipped']})")


def mean_std(vals):
    v = np.array(vals, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std())


def fmt(m, s):
    return "n/a" if np.isnan(m) else f"{m:.3f} +- {s:.3f}"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def make_figures(models, per_seed, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(models), figsize=(6.2 * len(models), 7.5), squeeze=False)
    for r, attr in enumerate(("race", "gender")):
        for c, ft in enumerate(models):
            ax = axes[r][c]
            seeds = list(per_seed[ft])
            groups = sorted({g for s in seeds for g in per_seed[ft][s][attr]["groups"]})
            x = np.arange(len(groups))
            for k, (metric, label) in enumerate((("accuracy", "Accuracy"), ("tpr", "TPR (fake caught)"),
                                                 ("fpr", "FPR (real flagged)"))):
                ms = [mean_std([per_seed[ft][s][attr]["groups"].get(g, {}).get(metric, float("nan"))
                                for s in seeds]) for g in groups]
                ax.bar(x + (k - 1) * 0.27, [np.nan_to_num(m[0]) for m in ms], 0.27,
                       yerr=[np.nan_to_num(m[1]) for m in ms], capsize=2, label=label)
            ns = [int(round(np.mean([per_seed[ft][s][attr]["groups"].get(g, {}).get("n", 0) for s in seeds])))
                  for g in groups]
            ax.set_xticks(x)
            ax.set_xticklabels([f"{g}\n(n={n})" for g, n in zip(groups, ns)], fontsize=8,
                               rotation=20 if attr == "race" else 0)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{ft.replace('_', ' ')} - by {attr}")
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            if r == 0 and c == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"Per-group detection performance (mean +- std over {len(seeds)} seed(s))")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_group_metrics.png"), dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, attr in zip(axes, ("race", "gender")):
        keys = ("DPD", "EOD", "EODds", "WGA")
        x = np.arange(len(keys))
        w = 0.8 / len(models)
        for i, ft in enumerate(models):
            seeds = list(per_seed[ft])
            ms = [mean_std([per_seed[ft][s][attr][k] for s in seeds]) for k in keys]
            ax.bar(x + (i - (len(models) - 1) / 2) * w, [np.nan_to_num(m[0]) for m in ms], w,
                   yerr=[np.nan_to_num(m[1]) for m in ms], capsize=3, label=ft.replace("_", " "))
        ax.set_xticks(x)
        ax.set_xticklabels(keys)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Fairness gaps by {attr}")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)
    fig.text(0.5, 0.005, "Lower DPD / EOD / EODds and higher WGA = more even behaviour", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(out_dir, "fig_gap_comparison.png"), dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fusion_type", nargs="+", default=["cross_attention"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--pred_dir", default="results/multimodal")
    p.add_argument("--split_csv", default="data/multimodal_dataset/splits/test.csv")
    p.add_argument("--output_dir", default="results/fairness")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    info = load_split(args.split_csv)
    os.makedirs(args.output_dir, exist_ok=True)

    per_seed = {}
    for ft in args.fusion_type:
        per_seed[ft] = {}
        for s in args.seeds:
            path = os.path.join(args.pred_dir, f"predictions_multimodal_{ft}_seed{s}.csv")
            if not os.path.exists(path):
                print(f"[skip] missing {path}")
                continue
            rows = load_predictions(path)
            rep = {"race": attribute_report(rows, info, "race"),
                   "gender": attribute_report(rows, info, "gender")}
            per_seed[ft][s] = rep
            if args.verbose:
                print(f"\n===== {ft}, seed {s} =====")
                print_report("Race", rep["race"])
                print_report("Gender", rep["gender"])
            with open(os.path.join(args.output_dir, f"fairness_{ft}_seed{s}.json"), "w") as f:
                json.dump(rep, f, indent=2)
    models = [ft for ft in args.fusion_type if per_seed.get(ft)]
    if not models:
        raise SystemExit("No prediction CSVs found. Run test_multimodal.py first.")

    group_rows, gap_rows = [], []
    print(f"\n{'model':<16}{'attr':<8}{'group':<24}{'n':>6}{'accuracy':>16}{'TPR':>16}{'FPR':>16}{'P(fake)':>16}")
    for ft in models:
        seeds = list(per_seed[ft])
        for attr in ("race", "gender"):
            groups = sorted({g for s in seeds for g in per_seed[ft][s][attr]["groups"]})
            for g in groups:
                cell = {}
                for k in ("accuracy", "tpr", "fpr", "positive_rate"):
                    cell[k] = mean_std([per_seed[ft][s][attr]["groups"].get(g, {}).get(k, float("nan"))
                                        for s in seeds])
                n = int(round(np.mean([per_seed[ft][s][attr]["groups"].get(g, {}).get("n", 0) for s in seeds])))
                group_rows.append([ft, attr, g, n] + [fmt(*cell[k]) for k in ("accuracy", "tpr", "fpr", "positive_rate")])
                print(f"{ft:<16}{attr:<8}{g:<24}{n:>6}" + "".join(f"{fmt(*cell[k]):>16}" for k in
                      ("accuracy", "tpr", "fpr", "positive_rate")) + ("   (n<30)" if n < 30 else ""))
    print(f"\n{'model':<16}{'attr':<8}{'DPD':>16}{'EOD':>16}{'EODds':>16}{'WGA':>16}   seeds")
    for ft in models:
        seeds = list(per_seed[ft])
        for attr in ("race", "gender"):
            cells = [fmt(*mean_std([per_seed[ft][s][attr][k] for s in seeds])) for k in ("DPD", "EOD", "EODds", "WGA")]
            gap_rows.append([ft, attr] + cells + [len(seeds)])
            print(f"{ft:<16}{attr:<8}" + "".join(f"{c:>16}" for c in cells) + f"   {len(seeds)}")

    write_csv(os.path.join(args.output_dir, "group_table.csv"),
              ["model", "attribute", "group", "n", "accuracy", "tpr", "fpr", "positive_rate"], group_rows)
    write_csv(os.path.join(args.output_dir, "gap_table.csv"),
              ["model", "attribute", "DPD", "EOD", "EODds", "WGA", "n_seeds"], gap_rows)
    make_figures(models, per_seed, args.output_dir)
    print(f"\nSaved tables and figures to {args.output_dir}/")


if __name__ == "__main__":
    main()
