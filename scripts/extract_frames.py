import os
import sys
import cv2
import json
import argparse
import random
from pathlib import Path
from typing import List, Optional, Tuple, Dict

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def list_classes(input_root: Path) -> List[str]:
    classes = []
    for p in sorted(input_root.iterdir()):
        if p.is_dir():
            classes.append(p.name)
    return classes


def list_splits(class_dir: Path, expected_splits: List[str]) -> List[str]:
    splits = []
    for s in expected_splits:
        if (class_dir / s).exists():
            splits.append(s)
    return splits


def iter_videos(split_dir: Path):
    for p in sorted(split_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            yield p


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def parse_resize(resize: Optional[str]) -> Optional[Tuple[int, int]]:
    if not resize:
        return None
    try:
        w, h = resize.lower().split("x")
        return int(w), int(h)
    except Exception:
        raise ValueError("Invalid --resize format. Use WIDTHxHEIGHT, e.g. 640x360")


def extract_frames_from_video(
    video_path: Path,
    out_dir: Path,
    target_fps: float,
    max_frames: Optional[int] = None,
    resize: Optional[Tuple[int, int]] = None,
    uniform_frames: Optional[int] = None,
) -> int:
    """
    Extract frames from video.
    
    If uniform_frames is set, extract exactly N frames evenly distributed.
    Otherwise, use FPS-based sampling with optional max_frames cap.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    ensure_dir(out_dir)

    # UNIFORM MODE: Extract fixed number of frames evenly distributed
    if uniform_frames is not None and uniform_frames > 0:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            return 0
        
        # Calculate which frames to extract
        if uniform_frames >= total_frames:
            # Extract all frames
            frame_indices = list(range(total_frames))
        else:
            # Evenly distribute uniform_frames across total_frames
            frame_indices = [int(i * total_frames / uniform_frames) for i in range(uniform_frames)]
        
        saved = 0
        for out_idx, frame_idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            if resize:
                frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
            frame_name = f"{out_idx:06d}.jpg"
            cv2.imwrite(str(out_dir / frame_name), frame)
            saved += 1
        
        cap.release()
        return saved

    # FPS-BASED MODE: Original behavior
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    src_fps = src_fps if src_fps and src_fps > 0 else 30.0

    # Determine sampling interval
    if target_fps <= 0:
        interval = 1
    else:
        interval = max(1, int(round(src_fps / target_fps)))

    saved = 0
    idx = 0
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # sample every N frames
        if idx % interval == 0:
            if resize:
                frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
            frame_name = f"{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_dir / frame_name), frame)
            saved += 1
            frame_idx += 1
            if max_frames is not None and saved >= max_frames:
                break
        idx += 1

    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser(description="Extract frames from class-labeled videos.")
    parser.add_argument("--input-root", required=True, help="Root folder containing class subfolders (each with train/test).")
    parser.add_argument("--output-root", default="frames", help="Output root for extracted frame images.")
    parser.add_argument("--splits", default="train,test", help="Comma-separated split names to process, default train,test.")
    parser.add_argument("--fps", type=float, default=2.0, help="Target frames per second to sample from each video.")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames per video to extract (optional).")
    parser.add_argument("--uniform-frames", type=int, default=None, help="Extract exactly N frames evenly from each video (overrides --fps).")
    parser.add_argument("--resize", type=str, default=None, help="Resize frame to WIDTHxHEIGHT (e.g. 640x360). Optional.")
    parser.add_argument("--val-split", type=float, default=0.0, help="Fraction of train data to use as validation (e.g. 0.2 = 20%%). Creates train/val/test splits.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for validation split reproducibility.")
    parser.add_argument("--dry-run", action="store_true", help="Do not write files; only report counts.")

    args = parser.parse_args()

    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    
    # Set random seed for reproducibility
    random.seed(args.seed)
    resize = parse_resize(args.resize)

    if not input_root.exists():
        print(f"ERROR: input root not found: {input_root}", file=sys.stderr)
        sys.exit(1)

    classes = list_classes(input_root)
    if not classes:
        print("ERROR: No class folders found under input root.", file=sys.stderr)
        sys.exit(1)

    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "fps": args.fps,
        "max_frames": args.max_frames,
        "uniform_frames": args.uniform_frames,
        "resize": resize,
        "splits": splits,
        "classes": classes,
        "videos": {},
        "frames_saved": {},
    }
    # Iterate over classes
    iterator = classes if tqdm is None else tqdm(classes, desc="Classes")
    for cls in iterator:
        class_dir = input_root / cls
        class_splits = list_splits(class_dir, splits)
        if not class_splits:
            continue

        for split in class_splits:
            videos = list(iter_videos(class_dir / split))
            summary["videos"].setdefault(cls, {})[split] = len(videos)

            # Handle optional train/val split
            if split == "train" and args.val_split > 0:
                random.shuffle(videos)
                val_count = int(len(videos) * args.val_split)
                val_videos = videos[:val_count]
                train_videos = videos[val_count:]

                summary["videos"][cls]["train"] = len(train_videos)
                summary["videos"][cls]["val"] = len(val_videos)

                # Train split
                for v in (tqdm(train_videos, desc=f"{cls}/train") if tqdm else train_videos):
                    out_dir = output_root / "train" / cls / v.stem
                    if args.dry_run:
                        continue
                    saved = extract_frames_from_video(
                        v,
                        out_dir,
                        args.fps,
                        args.max_frames,
                        resize,
                        args.uniform_frames,
                    )
                    summary["frames_saved"].setdefault(cls, {}).setdefault("train", 0)
                    summary["frames_saved"][cls]["train"] += saved

                # Validation split
                for v in (tqdm(val_videos, desc=f"{cls}/val") if tqdm else val_videos):
                    out_dir = output_root / "val" / cls / v.stem
                    if args.dry_run:
                        continue
                    saved = extract_frames_from_video(
                        v,
                        out_dir,
                        args.fps,
                        args.max_frames,
                        resize,
                        args.uniform_frames,
                    )
                    summary["frames_saved"].setdefault(cls, {}).setdefault("val", 0)
                    summary["frames_saved"][cls]["val"] += saved

            else:
                # Regular split processing
                for v in (tqdm(videos, desc=f"{cls}/{split}") if tqdm else videos):
                    out_dir = output_root / split / cls / v.stem
                    if args.dry_run:
                        continue
                    saved = extract_frames_from_video(
                        v,
                        out_dir,
                        args.fps,
                        args.max_frames,
                        resize,
                        args.uniform_frames,
                    )
                    summary["frames_saved"].setdefault(cls, {}).setdefault(split, 0)
                    summary["frames_saved"][cls][split] += saved

    # Write summary JSON
    ensure_dir(output_root)
    with open(output_root / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Additionally, write a flat labels.csv (path,label,split) for convenience
    if not args.dry_run:
        labels_path = output_root / "labels.csv"
        with open(labels_path, "w") as f:
            f.write("path,label,split\n")

            # Determine which splits were actually created
            actual_splits = list(splits)
            if args.val_split > 0 and "train" in actual_splits:
                # We produced both train and val from original train split
                actual_splits.remove("train")
                actual_splits.extend(["train", "val"])

            for cls in classes:
                for split in actual_splits:
                    split_dir = output_root / split / cls
                    if not split_dir.exists():
                        continue
                    for video_dir in sorted(split_dir.iterdir()):
                        if not video_dir.is_dir():
                            continue
                        for img in sorted(video_dir.iterdir()):
                            if img.suffix.lower() in {".jpg", ".png"}:
                                f.write(f"{img},{cls},{split}\n")

    print("Done. Summary written to:", output_root / "summary.json")
    if not args.dry_run:
        print("Labels CSV:", output_root / "labels.csv")


if __name__ == "__main__":
    main()
