#!/usr/bin/env python3
"""Quick script to check video durations and info in dataset."""
import cv2
import sys
from pathlib import Path
from collections import defaultdict

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def get_video_info(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    cap.release()
    return {
        "fps": fps,
        "frames": frame_count,
        "duration": duration,
        "resolution": f"{width}x{height}",
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python check_video_info.py <dataset_root>")
        sys.exit(1)
    
    root = Path(sys.argv[1])
    if not root.exists():
        print(f"ERROR: {root} not found")
        sys.exit(1)
    
    stats = defaultdict(lambda: {"count": 0, "durations": [], "frames": []})
    
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        
        for split_dir in class_dir.iterdir():
            if not split_dir.is_dir():
                continue
            split_name = split_dir.name
            
            for video in split_dir.iterdir():
                if video.suffix.lower() not in VIDEO_EXTS:
                    continue
                
                info = get_video_info(video)
                if info:
                    key = f"{class_name}/{split_name}"
                    stats[key]["count"] += 1
                    stats[key]["durations"].append(info["duration"])
                    stats[key]["frames"].append(info["frames"])
    
    # Print summary
    print("\n" + "="*70)
    print("VIDEO DATASET SUMMARY")
    print("="*70)
    
    for key in sorted(stats.keys()):
        s = stats[key]
        durations = s["durations"]
        frames = s["frames"]
        
        if not durations:
            continue
        
        avg_dur = sum(durations) / len(durations)
        min_dur = min(durations)
        max_dur = max(durations)
        avg_frames = sum(frames) / len(frames)
        
        print(f"\n{key}:")
        print(f"  Videos: {s['count']}")
        print(f"  Duration (avg): {avg_dur:.2f}s  (min: {min_dur:.2f}s, max: {max_dur:.2f}s)")
        print(f"  Frames (avg): {avg_frames:.0f}")
    
    print("\n" + "="*70)
    print("RECOMMENDATION:")
    print("  Use --uniform-frames 50-100 untuk konsistensi dataset")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
