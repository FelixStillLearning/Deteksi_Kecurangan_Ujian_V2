#!/usr/bin/env python3
"""Rapihkan dataset: re-split dan seimbangkan per kelas dengan proporsi train/val/test yang benar.

Contoh pakai:
  python scripts/rapihkan_dataset.py --source frames --out frames_balanced --mode copy
  python scripts/rapihkan_dataset.py --source frames --out frames_balanced --balance min --train 0.7 --val 0.15 --test 0.15

Fitur:
- Re-split video-level ke train/val/test dengan proporsi yang ditentukan
- Val diambil dari train portion (untuk hindari leakage)
- Balancing per kelas: min (ambil jumlah kelas paling sedikit), mean, median, atau custom
- Copy atau symlink frame ke folder output
- Tulis labels.csv baru dengan split yang sudah diperbaiki
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

import pandas as pd
import numpy as np

VALID_MODES = {"copy", "symlink"}
VALID_BALANCE = {"min", "mean", "median", "custom"}


def normalize_rel_path(p: str) -> str:
    p = str(p).strip()
    if p.startswith("frames/"):
        return p[len("frames/"):]
    return p


def extract_video_name(path: str) -> str:
    """Extract video folder name from path like 'frames/train/hand_phone/VID_xxx/000001.jpg'."""
    parts = Path(path).parts
    # Expected: frames / split / class / video / frame.jpg
    if len(parts) >= 5:
        return parts[3]  # video folder name
    return "unknown"


def materialize(row, src_root: Path, dst_root: Path, mode: str) -> None:
    rel = normalize_rel_path(row["path"])
    src = src_root / rel
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        if dst.exists():
            return
        dst.symlink_to(src)
    else:
        shutil.copy2(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=None, help="Folder sumber frames/ (default: auto-detect)")
    ap.add_argument("--out", type=Path, default=None, help="Folder output subset (default: frames_balanced di root project)")
    ap.add_argument("--balance", choices=VALID_BALANCE, default="min", help="Strategi balancing: min, mean, median, custom")
    ap.add_argument("--custom-target", type=int, default=None, help="Target jumlah video per kelas (jika balance=custom)")
    ap.add_argument("--train", type=float, default=0.7, help="Proporsi train (default 0.7)")
    ap.add_argument("--val", type=float, default=0.15, help="Proporsi val (default 0.15)")
    ap.add_argument("--test", type=float, default=0.15, help="Proporsi test (default 0.15)")
    ap.add_argument("--mode", choices=VALID_MODES, default="copy", help="copy atau symlink")
    ap.add_argument("--seed", type=int, default=42, help="Random seed untuk sample")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Auto-detect project root (assume script is in scripts/ subfolder)
    script_dir = Path(__file__).parent
    if script_dir.name == "scripts":
        project_root = script_dir.parent
    else:
        project_root = Path.cwd()

    # Set defaults
    src = args.source if args.source else project_root / "frames"
    out = args.out if args.out else project_root / "frames_balanced"
    mode = args.mode
    train_ratio = args.train
    val_ratio = args.val
    test_ratio = args.test

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train + val + test harus = 1.0")

    labels_csv = src / "labels.csv"
    if not labels_csv.exists():
        raise FileNotFoundError(
            f"labels.csv not found at {labels_csv}\n"
            f"Project root detected: {project_root}\n"
            f"Source dir: {src}\n"
            f"Hint: pastikan Anda menjalankan dari root project atau gunakan --source dengan path absolut"
        )

    out.mkdir(parents=True, exist_ok=True)
    print(f"Source: {src}")
    print(f"Output: {out}")
    print(f"Mode: {mode}")
    print(f"Split ratio: train={train_ratio}, val={val_ratio}, test={test_ratio}\n")

    df = pd.read_csv(labels_csv)
    for col in ("label", "path"):
        if col not in df.columns:
            raise ValueError(f"labels.csv missing column: {col}")
    df["label"] = df["label"].astype(str).str.strip()
    df["video"] = df["path"].apply(extract_video_name)

    # Group by kelas & video
    video_class_map = {}
    for label in df["label"].unique():
        sub = df[df["label"] == label]
        videos = sorted(sub["video"].unique())
        video_class_map[label] = videos
        print(f"Class {label}: {len(videos)} videos")

    # Tentukan target per kelas
    video_counts = {k: len(v) for k, v in video_class_map.items()}
    if args.balance == "min":
        target = min(video_counts.values())
    elif args.balance == "mean":
        target = int(np.mean(list(video_counts.values())))
    elif args.balance == "median":
        target = int(np.median(list(video_counts.values())))
    elif args.balance == "custom":
        if args.custom_target is None:
            raise ValueError("--custom-target harus diset jika --balance=custom")
        target = args.custom_target
    else:
        target = min(video_counts.values())

    print(f"Target video per kelas: {target}")

    # Pilih video per kelas (ambil random sebanyak target)
    selected_videos = {}
    for label, videos in video_class_map.items():
        if len(videos) <= target:
            picked = videos
        else:
            picked = list(np.random.choice(videos, size=target, replace=False))
        selected_videos[label] = picked
        print(f"Selected for {label}: {len(picked)} videos")

    # Split per kelas ke train/val/test (video-level)
    split_map = defaultdict(list)  # (label, split) -> list of videos
    for label, videos in selected_videos.items():
        n = len(videos)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        shuffled = list(videos)
        random.shuffle(shuffled)

        train_vids = shuffled[:n_train]
        val_vids = shuffled[n_train:n_train+n_val]
        test_vids = shuffled[n_train+n_val:]

        split_map[(label, "train")] = train_vids
        split_map[(label, "val")] = val_vids
        split_map[(label, "test")] = test_vids

        print(f"{label}: train={len(train_vids)} val={len(val_vids)} test={len(test_vids)}")

    # Buat subset df berdasarkan video yang terpilih & assign split baru
    out_rows = []
    for (label, split), vids in split_map.items():
        for vid in vids:
            mask = (df["label"] == label) & (df["video"] == vid)
            sub = df[mask].copy()
            sub["split"] = split
            out_rows.append(sub)

    if not out_rows:
        raise RuntimeError("No data selected; check input labels.csv")

    out_df = pd.concat(out_rows, ignore_index=True)

    # Salin/symlink file
    print("Materializing files...")
    for _, r in out_df.iterrows():
        materialize(r, src, out, mode)

    # Tulis labels.csv baru (path, label, split)
    out_labels = out / "labels.csv"
    out_df[["path", "label", "split"]].to_csv(out_labels, index=False)
    print(f"Done. Wrote subset labels to {out_labels}")
    print(f"Total rows subset: {len(out_df)}")
    
    # Print distribusi final
    final_dist = out_df.groupby(["split", "label"]).size().unstack(fill_value=0)
    print("\nDistribusi final per split x class:")
    print(final_dist)
    print(f"\nOutput dir: {out.resolve()}")


if __name__ == "__main__":
    main()
