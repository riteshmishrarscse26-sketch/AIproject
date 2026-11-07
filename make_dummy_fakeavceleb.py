#!/usr/bin/env python3
"""
Generate a small SYNTHETIC dataset in the FakeAVCeleb folder layout, for
debugging the pipeline only (nothing meaningful can be learned from it).

Layout produced (same as the real dataset):
  <out>/<Category>/<Race>/<gender>/<idXXXXX>/<NNNNN>.mp4
  <out>/meta_data.csv

Categories (n/4 clips each):
  RealVideo-RealAudio, RealVideo-FakeAudio, FakeVideo-RealAudio, FakeVideo-FakeAudio

"Real" video = clean test pattern, "fake" video = same pattern + temporal noise.
"Real" audio = sine tone, "fake" audio = pink noise. So the classes are easy to
separate and a working pipeline should overfit quickly.

Usage (run from the project root):
  python make_dummy_fakeavceleb.py                      # 100 clips -> data/FakeAVCeleb
  python make_dummy_fakeavceleb.py --n 200 --out data/FakeAVCeleb --seconds 3
Requires ffmpeg:  sudo apt install ffmpeg
"""
import argparse
import csv
import random
import shutil
import subprocess
import sys
from pathlib import Path

CATEGORIES = [
    ("RealVideo-RealAudio", False, False),
    ("RealVideo-FakeAudio", False, True),
    ("FakeVideo-RealAudio", True, False),
    ("FakeVideo-FakeAudio", True, True),
]
RACES = ["African", "Asian (East)", "Asian (South)",
         "Caucasian (American)", "Caucasian (European)"]
GENDERS = ["men", "women"]


def make_clip(path: Path, fake_v: bool, fake_a: bool, seconds: float,
              size: int, fps: int, rng: random.Random) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hue = rng.randint(0, 359)
    vf = f"hue=h={hue}"
    if fake_v:
        vf += ",noise=alls=40:allf=t"
    vsrc = f"testsrc2=size={size}x{size}:rate={fps}:duration={seconds}"
    if fake_a:
        asrc = f"anoisesrc=color=pink:amplitude=0.3:sample_rate=16000:duration={seconds}"
    else:
        freq = rng.randint(180, 900)
        asrc = f"sine=frequency={freq}:sample_rate=16000:duration={seconds}"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", vsrc,
        "-f", "lavfi", "-i", asrc,
        "-vf", vf,
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "16000", "-ac", "1",
        "-t", str(seconds), "-shortest", str(path),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/FakeAVCeleb")
    ap.add_argument("--n", type=int, default=100, help="total clips")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found. Install it: sudo apt install ffmpeg")

    rng = random.Random(a.seed)
    out = Path(a.out)
    per_cat = a.n // len(CATEGORIES)
    rows, counter = [], 0

    for cat, fake_v, fake_a in CATEGORIES:
        for i in range(per_cat):
            race = RACES[counter % len(RACES)]
            gender = GENDERS[(counter // len(RACES)) % 2]
            ident = f"id{(counter % 20) + 1:05d}"
            rel = Path(cat) / race / gender / ident / f"{counter:05d}.mp4"
            make_clip(out / rel, fake_v, fake_a, a.seconds, a.size, a.fps, rng)
            rows.append({
                "source": ident, "target1": ident if fake_v else "-",
                "target2": ident if fake_a else "-",
                "method": "synthetic" if (fake_v or fake_a) else "real",
                "category": cat[0],  # R / F style marker
                "type": cat, "race": race, "gender": gender,
                "path": str(rel.parent),
                "filename": rel.name,
            })
            counter += 1
            if counter % 10 == 0:
                print(f"{counter}/{per_cat * len(CATEGORIES)} clips done")

    with open(out / "meta_data.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nDone: {counter} clips in {out}/  (+ meta_data.csv)")
    print("Next: python scripts/prepare_fakeavceleb.py")


if __name__ == "__main__":
    main()
