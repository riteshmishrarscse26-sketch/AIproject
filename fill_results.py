"""Insert result slides into the project deck. Small files only, no extra disk use."""
import argparse, copy, csv, glob, json, os
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

FUSIONS = ["concat", "cross_attention"]
NICE = {"concat": "Concatenation", "cross_attention": "Cross-attention"}


def ms(v):
    v = np.array(v, float)
    return f"{v.mean():.3f} ± {v.std():.3f}" if len(v) else "n/a"


def load_baseline(d):
    rows = []
    for ft in FUSIONS:
        files = sorted(glob.glob(os.path.join(d, f"metrics_{ft}_seed*.json")))
        vals = {k: [] for k in ("auroc", "eer", "accuracy", "f1", "precision", "recall")}
        for f in files:
            o = json.load(open(f))["overall"]
            for k in vals:
                vals[k].append(o[k])
        if files:
            rows.append([NICE[ft]] + [ms(vals[k]) for k in vals] + [str(len(files))])
    return rows


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def new_slide(prs, title, idx):
    ref = prs.slides[6]  # "Demographic Bias Analysis": copy its title formatting exactly
    ref_title = [sh for sh in ref.shapes if sh.is_placeholder and sh.placeholder_format.type == 1][0]
    s = prs.slides.add_slide(ref.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    el = copy.deepcopy(ref_title._element)
    s.shapes._spTree.append(el)
    el.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/main}t")[0].text = title
    lst = prs.slides._sldIdLst
    sid = lst[-1]
    lst.remove(sid)
    lst.insert(idx, sid)
    return s


def add_table(s, rows, left, top, width, font=7, col_w=None):
    h = Inches(0.22) * len(rows)
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), h).table
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(val)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(font)
                    run.font.name = 'Tahoma'
                    run.font.bold = (r == 0)
                    run.font.color.rgb = RGBColor(0, 0, 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xE8, 0xE8, 0xE8) if r == 0 else RGBColor(255, 255, 255)
    if col_w:
        for i, w in enumerate(col_w):
            t.columns[i].width = Inches(w)
    return t


def add_note(s, text, top, left=0.45, width=5.4, size=8, h=0.5):
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(h))
    tb.text_frame.word_wrap = True
    tb.text_frame.text = text
    for p in tb.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", required=True)
    ap.add_argument("--mm_dir", default="results/multimodal")
    ap.add_argument("--fair_dir", default="results/fairness")
    ap.add_argument("--after_slide", type=int, default=9)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    prs = Presentation(a.deck)
    pos = a.after_slide
    n_added = 0

    base = load_baseline(a.mm_dir)
    if base:
        s = new_slide(prs, "Results: Baseline Detection (test set, identity-disjoint)", pos + n_added)
        add_table(s, [["Model", "AUROC", "EER", "Accuracy", "F1", "Precision", "Recall", "n"]] + base,
                  0.45, 0.8, 5.4, 7, [0.95, 0.75, 0.7, 0.7, 0.65, 0.7, 0.65, 0.3])
        add_note(s, "Mean ± std over seeds (n = number of seeds). The test set has only 78 real clips against 2,811 fake, so "
                    "accuracy is dominated by the fake class; read AUROC and EER first. Both fusion models "
                    "use fixed random-init feature extractors (no pretraining).", 0.8 + 0.22 * (len(base) + 1) + 0.2)
        n_added += 1

    gp, grp = os.path.join(a.fair_dir, "gap_table.csv"), os.path.join(a.fair_dir, "group_table.csv")
    if os.path.exists(gp):
        g = read_csv(gp)
        s = new_slide(prs, "Results: Fairness Gaps", pos + n_added)
        rows = [["Model", "Attribute", "DPD", "EOD", "EODds", "WGA"]] + \
               [[NICE.get(r[0], r[0]), r[1]] + r[2:6] for r in g[1:]]
        add_table(s, rows, 0.45, 0.8, 5.4, 7, [1.1, 0.7, 0.9, 0.9, 0.9, 0.9])
        add_note(s, "Lower DPD / EOD / EODds and higher WGA mean more even behaviour. Positive class = fake. "
                    "id00020 and id00018 are excluded. Groups with n < 30 are unreliable.",
                 0.8 + 0.22 * len(rows) + 0.2)
        n_added += 1
    if os.path.exists(grp):
        g = read_csv(grp)[1:]
        for attr in ("race", "gender"):
            rows = [["Model", "Group", "n", "Accuracy", "TPR", "FPR"]] + \
                   [[NICE.get(r[0], r[0]), r[2], r[3], r[4], r[5], r[6]] for r in g if r[1] == attr]
            if len(rows) < 2:
                continue
            s = new_slide(prs, f"Results: Performance by {attr.capitalize()} Group", pos + n_added)
            add_table(s, rows, 0.3, 0.7, 5.7, 5 if len(rows) > 12 else 6, [1.0, 1.5, 0.5, 0.95, 0.95, 0.95])
            n_added += 1
    for fig, title in (("fig_gap_comparison.png", "Results: Fairness Gap Comparison"),
                       ("fig_group_metrics.png", "Results: Per-group Accuracy, TPR and FPR")):
        p = os.path.join(a.fair_dir, fig)
        if os.path.exists(p):
            s = new_slide(prs, title, pos + n_added)
            from PIL import Image
            w, h = Image.open(p).size
            maxw, maxh = 5.4, 2.65
            sc = min(maxw / w, maxh / h)
            s.shapes.add_picture(p, Inches(0.45 + (maxw - w * sc) / 2), Inches(0.75), Inches(w * sc), Inches(h * sc))
            n_added += 1

    out = a.out or a.deck.replace(".pptx", "_with_results.pptx")
    prs.save(out)
    print(f"Added {n_added} slide(s) after slide {pos}. Saved {out}")


if __name__ == "__main__":
    main()
