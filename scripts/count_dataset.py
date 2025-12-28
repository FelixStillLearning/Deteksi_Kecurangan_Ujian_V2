#!/usr/bin/env python3
"""Count dataset samples per class (and per split).

Works with the project structure:
  frames/
    labels.csv   (optional but recommended)
    train/<class>/<video>/<frame>.jpg
    val/<class>/<video>/<frame>.jpg
    test/<class>/<video>/<frame>.jpg

Usage:
  python scripts/count_dataset.py --frames-dir frames
  python scripts/count_dataset.py --frames-dir frames --mode scan

Modes:
  - csv  : count from frames/labels.csv (fast)
  - scan : count by scanning frames/{split}/{class}/**/*.jpg (authoritative)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def count_from_csv(frames_dir: Path) -> dict:
    labels_csv = frames_dir / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(f"labels.csv not found at: {labels_csv}")

    df = pd.read_csv(labels_csv)
    if not {"split", "label"}.issubset(df.columns):
        raise ValueError(f"labels.csv must contain columns split,label. Got: {list(df.columns)}")

    # normalize
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df["label"] = df["label"].astype(str).str.strip()

    out = {}
    out["total_rows"] = int(len(df))
    out["by_split"] = df["split"].value_counts().to_dict()
    out["by_label"] = df["label"].value_counts().to_dict()

    pivot = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    out["by_split_label"] = pivot
    return out


def count_by_scanning(frames_dir: Path) -> dict:
    counts = Counter()
    by_split = Counter()
    by_split_label = defaultdict(Counter)

    for split in SPLITS:
        split_dir = frames_dir / split
        if not split_dir.exists():
            continue
        for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            label = label_dir.name
            n = 0
            # frame files are under video subfolders
            for p in label_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in IMG_EXTS:
                    n += 1
            counts[label] += n
            by_split[split] += n
            by_split_label[split][label] += n

    out = {
        "total_frames": int(sum(by_split.values())),
        "by_split": dict(by_split),
        "by_label": dict(counts),
        "by_split_label": by_split_label,
    }
    return out


def print_table_by_split_label(by_split_label) -> None:
    # by_split_label can be a pandas pivot table OR dict-of-counters
    if hasattr(by_split_label, "to_string"):
        print("\nCounts per split x label:")
        print(by_split_label.to_string())
        return

    # build a small aligned table
    labels = sorted({lbl for sp in by_split_label for lbl in by_split_label[sp].keys()})
    splits = [sp for sp in SPLITS if sp in by_split_label]

    if not splits:
        print("\nNo split folders found.")
        return

    # header
    colw = max(10, max((len(l) for l in labels), default=10))
    print("\nCounts per split x label:")
    print(" " * 10 + " ".join(l.rjust(colw) for l in labels))
    for sp in splits:
        row = [str(by_split_label[sp].get(l, 0)).rjust(colw) for l in labels]
        print(sp.ljust(10) + " ".join(row))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", type=Path, default=Path("frames"), help="Path to frames/ directory")
    ap.add_argument("--mode", choices=("csv", "scan"), default="csv", help="Count from labels.csv or scan folders")
    args = ap.parse_args()

    frames_dir = args.frames_dir
    if not frames_dir.exists():
        raise FileNotFoundError(f"frames dir not found: {frames_dir}")

    if args.mode == "csv":
        res = count_from_csv(frames_dir)
        print(f"Frames dir: {frames_dir.resolve()}")
        print(f"Total rows (labels.csv): {res['total_rows']}")
        print(f"By split: {res['by_split']}")
        print(f"By label: {res['by_label']}")
        print_table_by_split_label(res["by_split_label"])
    else:
        res = count_by_scanning(frames_dir)
        print(f"Frames dir: {frames_dir.resolve()}")
        print(f"Total frames (scan): {res['total_frames']}")
        print(f"By split: {res['by_split']}")
        print(f"By label: {res['by_label']}")
        print_table_by_split_label(res["by_split_label"])


if __name__ == "__main__":
    main()
