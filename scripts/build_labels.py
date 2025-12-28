#!/usr/bin/env python3
"""Rebuild labels.csv (and dataset_report.json) by scanning an extracted frame folder.

This fixes "missing" issues when frames were regenerated/moved but labels.csv was not.

Expected directory structure:
  frames/{split}/{class}/{video}/{frame}.jpg

Outputs:
  - frames/labels.csv with columns: path,label,split
  - frames/reports/dataset_report.json with counts and per-video frame counts
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class Row:
    path: str
    label: str
    split: str


def iter_frame_files(frames_root: Path, splits: List[str]) -> Iterable[Tuple[str, str, Path]]:
    """Yield (split, label, frame_path)."""
    for split in splits:
        split_dir = frames_root / split
        if not split_dir.exists() or not split_dir.is_dir():
            continue

        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            label = class_dir.name

            # Support either frames/{split}/{label}/{video}/000001.jpg
            # or, less likely, frames/{split}/{label}/000001.jpg
            for p in sorted(class_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    yield split, label, p


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_csv(path: Path, rows: List[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        for r in rows:
            w.writerow([r.path, r.label, r.split])

    tmp.replace(path)


def maybe_backup(path: Path) -> None:
    if not path.exists():
        return
    bak = path.with_suffix(path.suffix + ".bak")
    if not bak.exists():
        path.replace(bak)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build frames/labels.csv by scanning extracted frame folders.")
    ap.add_argument("--frames-root", default="frames", help="Root frames folder (default: frames).")
    ap.add_argument("--splits", default="train,val,test", help="Comma-separated splits to include.")
    ap.add_argument("--output-csv", default="frames/labels.csv", help="Output CSV path.")
    ap.add_argument("--output-report", default="frames/reports/dataset_report.json", help="Output report JSON path.")
    ap.add_argument("--relative-to", default=".", help="Make CSV paths relative to this folder (default: repo root).")
    ap.add_argument("--no-backup", action="store_true", help="Do not create .bak files when overwriting outputs.")

    args = ap.parse_args()

    frames_root = Path(args.frames_root)
    rel_base = Path(args.relative_to).resolve()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    if not frames_root.exists():
        raise SystemExit(f"frames root not found: {frames_root}")

    rows: List[Row] = []
    per_split = Counter()
    per_class = Counter()
    per_split_class: Dict[str, Counter] = defaultdict(Counter)
    per_video_frame_counts: Dict[str, Dict[str, int]] = defaultdict(dict)

    for split, label, p in iter_frame_files(frames_root, splits):
        try:
            rel_path = p.resolve().relative_to(rel_base)
        except Exception:
            # Fallback to a path relative to frames_root
            rel_path = p

        row = Row(path=str(rel_path).replace(os.sep, "/"), label=label, split=split)
        rows.append(row)

        per_split[split] += 1
        per_class[label] += 1
        per_split_class[split][label] += 1

        per_video_frame_counts[split][row.path] = 1

    # Sort rows for stable diffs
    rows.sort(key=lambda r: (r.split, r.label, r.path))

    out_csv = Path(args.output_csv)
    out_report = Path(args.output_report)

    if not args.no_backup:
        maybe_backup(out_csv)
        maybe_backup(out_report)

    atomic_write_csv(out_csv, rows)

    report = {
        "splits": sorted(list(per_split.keys())),
        "classes": sorted(list(per_class.keys())),
        "counts": {
            "per_split": dict(per_split),
            "per_class": dict(per_class),
            "per_split_class": {k: dict(v) for k, v in per_split_class.items()},
        },
        "per_video_frame_counts": per_video_frame_counts,
    }

    atomic_write_text(out_report, json.dumps(report, indent=2, ensure_ascii=False))

    print("OK")
    print(f"  wrote: {out_csv} (rows={len(rows)})")
    print(f"  wrote: {out_report}")
    print(f"  splits: {dict(per_split)}")
    print(f"  classes: {dict(per_class)}")


if __name__ == "__main__":
    main()
