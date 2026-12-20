"""Track lips in a video and write an annotated video plus a CSV of points.

Examples:
    python -m lipmotion.track --input data/sample.mp4
    python -m lipmotion.track --input data/sample.mp4 --show-raw --crops
    python -m lipmotion.track --input 0 --show          # webcam, live window
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from .draw import draw_lips, mouth_box
from .tracker import DEFAULT_MODEL_PATH, LipTracker

CROP_SIZE = 96


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Detect and track lips in a video.")
    p.add_argument("--input", required=True, help="video file, or a webcam index such as 0")
    p.add_argument("--output-dir", default="outputs", help="where results are written")
    p.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="face_landmarker.task path")
    p.add_argument("--no-smoothing", action="store_true", help="turn temporal smoothing off")
    p.add_argument("--min-cutoff", type=float, default=1.0, help="smoothing: lower = smoother")
    p.add_argument("--beta", type=float, default=0.05, help="smoothing: higher = less lag")
    p.add_argument("--max-gap", type=int, default=5, help="frames to hold the last position")
    p.add_argument("--show-raw", action="store_true", help="also draw unsmoothed points")
    p.add_argument("--crops", action="store_true",
                   help=f"also write a {CROP_SIZE}x{CROP_SIZE} mouth-region video")
    p.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    p.add_argument("--resize-width", type=int, default=0,
                   help="downscale frames to this width first (faster on CPU)")
    p.add_argument("--show", action="store_true", help="show a live window (not on Colab)")
    return p.parse_args(argv)


def open_capture(source: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open input: {source}")
    return cap


def crop_mouth(frame: np.ndarray, points: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Square crop centred on the mouth, resized to ``size`` x ``size``."""
    x, y, w, h = mouth_box(points, pad=0.3)
    side = max(w, h, 1)
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = cx - side // 2, cy - side // 2
    padded = cv2.copyMakeBorder(frame, side, side, side, side, cv2.BORDER_REPLICATE)
    crop = padded[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def csv_header(n_points: int) -> list[str]:
    cols = ["frame", "time_s", "detected"]
    for kind in ("smooth", "raw"):
        cols += [f"{kind}_{axis}{i}" for i in range(n_points) for axis in ("x", "y")]
    return cols


def csv_row(lip, n_points: int) -> list:
    row = [lip.frame_index, f"{lip.timestamp:.4f}", int(lip.detected)]
    for pts in (lip.smoothed, lip.raw):
        if pts is None:
            row += [""] * (2 * n_points)
        else:
            row += [f"{v:.2f}" for v in pts.reshape(-1)]
    return row


def main(argv=None) -> None:
    args = parse_args(argv)
    cap = open_capture(args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    if fps <= 1 or fps > 240:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "webcam" if args.input.isdigit() else Path(args.input).stem
    video_path = out_dir / f"{stem}_lips.mp4"
    crops_path = out_dir / f"{stem}_mouth.mp4"
    csv_path = out_dir / f"{stem}_lips.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = crop_writer = None
    n_points = 40
    frame_index = detected = 0
    start = time.time()

    tracker = LipTracker(
        model_path=args.model,
        smoothing=not args.no_smoothing,
        min_cutoff=args.min_cutoff,
        beta=args.beta,
        max_gap=args.max_gap,
    )
    with tracker, open(csv_path, "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(csv_header(n_points))
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and frame_index >= args.max_frames):
                break
            if args.resize_width and frame.shape[1] > args.resize_width:
                scale = args.resize_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            lip = tracker.process(frame, frame_index, frame_index / fps)
            detected += lip.detected
            table.writerow(csv_row(lip, n_points))

            annotated = draw_lips(frame, lip, show_raw=args.show_raw)
            if writer is None:
                h, w = annotated.shape[:2]
                writer = cv2.VideoWriter(str(video_path), fourcc, fps, (w, h))
            writer.write(annotated)

            if args.crops:
                if crop_writer is None:
                    crop_writer = cv2.VideoWriter(str(crops_path), fourcc, fps,
                                                  (CROP_SIZE, CROP_SIZE))
                crop = (crop_mouth(frame, lip.smoothed[:20]) if lip.smoothed is not None
                        else np.zeros((CROP_SIZE, CROP_SIZE, 3), np.uint8))
                crop_writer.write(crop)

            if args.show:
                cv2.imshow("lip tracking (q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
            if frame_index % 100 == 0:
                done = f"/{total}" if total > 0 else ""
                print(f"  {frame_index}{done} frames, {frame_index / (time.time() - start):.1f} fps")

    cap.release()
    for w in (writer, crop_writer):
        if w is not None:
            w.release()
    if args.show:
        cv2.destroyAllWindows()

    if frame_index == 0:
        raise SystemExit("No frames were read from the input.")
    elapsed = time.time() - start
    print(f"Processed {frame_index} frames in {elapsed:.1f}s ({frame_index / elapsed:.1f} fps)")
    print(f"Face found in {detected}/{frame_index} frames ({100 * detected / frame_index:.0f}%)")
    print(f"Annotated video: {video_path}")
    if args.crops:
        print(f"Mouth crops:     {crops_path}")
    print(f"Lip points CSV:  {csv_path}")


if __name__ == "__main__":
    main()
