
    
  
#!/usr/bin/env python3
"""
Read-only audit for the FakeAVCeleb project.

Run from the project root:
    python3 audit_splits.py

Creates:
    split_audit.txt

This script does not modify the dataset or train any model.
"""
import csv
import re
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
SPLIT_DIRS = [
    ROOT / "data/verified_v1/splits",
    ROOT / "data/multimodal_dataset/splits",
]
PREPARED_DIRS = [
    ROOT / "data/processed/video_frames",
    ROOT / "data/processed/audio_wav",
    ROOT / "data/features/video",
    ROOT / "data/features/audio",
]
SPLIT_NAMES = ("train", "val", "test")


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)


def identity_from_row(row):
    # Prefer an explicit identity-like column.
    for key, value in row.items():
        if value and any(token in key.lower() for token in
                         ("identity", "person", "subject", "speaker")):
            value = str(value).strip()
            if value:
                match = re.search(r"id\d{5}", value, re.IGNORECASE)
                return match.group(0).lower() if match else value

    # Otherwise infer idXXXXX from any path-like field.
    for value in row.values():
        if value:
            match = re.search(r"id\d{5}", str(value), re.IGNORECASE)
            if match:
                return match.group(0).lower()
    return None


def sample_key(row):
    # Print likely sample/path fields to help verify paired audio/video entries.
    preferred = []
    for key, value in row.items():
        if value and any(token in key.lower() for token in
                         ("path", "file", "video", "audio", "sample", "clip")):
            preferred.append(f"{key}={value}")
    return " | ".join(preferred[:5]) if preferred else str(row)


def main():
    out = []
    def p(*args):
        out.append(" ".join(str(x) for x in args))

    p("FAKEAVCELEB SPLIT AND PREPARED-DATA AUDIT")
    p("Project root:", ROOT)
    p("This is a read-only diagnostic; no files are changed.")
    p("=" * 78)

    for split_dir in SPLIT_DIRS:
        p("\nSPLIT DIRECTORY:", split_dir.relative_to(ROOT)
          if split_dir.exists() else split_dir)
        p("-" * 78)
        if not split_dir.exists():
            p("NOT FOUND")
            continue

        split_rows = {}
        for split in SPLIT_NAMES:
            path = split_dir / f"{split}.csv"
            if not path.exists():
                p(f"{split}: MISSING")
                continue
            columns, rows = read_csv(path)
            split_rows[split] = rows
            p(f"\n{split.upper()}: {len(rows)} rows")
            p("Columns:", columns)
            for row in rows[:3]:
                p("Example:", sample_key(row))

        if all(name in split_rows for name in SPLIT_NAMES):
            identity_sets = {
                name: {identity_from_row(row) for row in rows
                       if identity_from_row(row)}
                for name, rows in split_rows.items()
            }
            p("\nIDENTITY COUNTS (explicit column or idXXXXX inferred from paths)")
            for name in SPLIT_NAMES:
                p(f"{name}: {len(identity_sets[name])} unique identities")
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                overlap = identity_sets[a] & identity_sets[b]
                p(f"{a} ∩ {b}: {len(overlap)} overlapping identities")
                if overlap:
                    p("Overlap examples:", sorted(overlap)[:20])

            p("\nJOINT LABEL / MODALITY LABEL COUNTS")
            for name, rows in split_rows.items():
                for col in rows[0].keys() if rows else []:
                    if any(token in col.lower() for token in
                           ("label", "fake", "real", "target")):
                        counts = Counter(str(r.get(col, "")).strip() for r in rows)
                        p(f"{name}.{col}: {dict(counts)}")

    p("\n" + "=" * 78)
    p("PREPARED FILE COUNTS")
    for folder in PREPARED_DIRS:
        if not folder.exists():
            p(f"{folder.relative_to(ROOT)}: NOT FOUND")
            continue
        files = [x for x in folder.rglob("*") if x.is_file()]
        p(f"{folder.relative_to(ROOT)}: {len(files)} files")
        for item in files[:5]:
            p("  example:", item.relative_to(ROOT))

    p("\n" + "=" * 78)
    p("RAW DATASET CATEGORY FILE COUNTS")
    raw_root = ROOT / "data/FakeAVCeleb"
    categories = [
        "FakeVideo-FakeAudio",
        "FakeVideo-RealAudio",
        "RealVideo-FakeAudio",
        "RealVideo-RealAudio",
    ]
    if raw_root.exists():
        for category in categories:
            folder = raw_root / category
            if folder.exists():
                all_files = [x for x in folder.rglob("*") if x.is_file()]
                video_files = [x for x in all_files
                               if x.suffix.lower() in
                               (".mp4", ".avi", ".mov", ".mkv", ".webm")]
                p(f"{category}: {len(all_files)} files total; "
                  f"{len(video_files)} recognized video files")
            else:
                p(f"{category}: NOT FOUND")
    else:
        p("Raw dataset root not found:", raw_root)

    p("\nAUDIT COMPLETE")
    report = "\n".join(out) + "\n"
    output_path = ROOT / "split_audit.txt"
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report to: {output_path}")


if __name__ == "__main__":
    main()

