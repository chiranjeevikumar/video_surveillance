#!/usr/bin/env python3
"""
Video Surveillance CLI

Usage:
    python run.py --video input.mp4 --zones zones.json --output results/

Run with --help for full options.
"""

import argparse
import json
import logging
import sys
from pathlib import Path


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Video Surveillance: Detection, Tracking & Event Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic run
  python run.py --video footage.mp4 --zones configs/zones.json --output results/

  # With specific model and sampling
  python run.py --video footage.mp4 --zones configs/zones.json --output results/ \\
                --model yolov8s.pt --sample-rate 2 --conf 0.5

  # CPU-only with frame limit (for testing)
  python run.py --video footage.mp4 --zones configs/zones.json --output results/ \\
                --device cpu --max-frames 300 --save-frames

  # Multi-video batch
  python run.py --video vid1.mp4 vid2.mp4 --zones configs/zones.json --output results/
        """,
    )

    # I/O
    parser.add_argument(
        "--video",
        nargs="+",
        required=True,
        help="Path(s) to input video file(s). Multiple videos processed sequentially.",
    )
    parser.add_argument(
        "--zones",
        required=True,
        help="Path to zones JSON config file.",
    )
    parser.add_argument(
        "--output",
        default="results/",
        help="Output directory for annotated video and event logs. Default: results/",
    )

    # Detection
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        choices=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"],
        help="YOLOv8 model variant. Larger = more accurate, slower. Default: yolov8n.pt",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Detection confidence threshold (0-1). Default: 0.4",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (0-1). Default: 0.45",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Inference device: 'cpu', 'cuda', 'mps'. Auto-selects if not set.",
    )

    # Tracking
    parser.add_argument(
        "--track-threshold",
        type=float,
        default=0.25,
        help="ByteTrack activation threshold. Default: 0.25",
    )
    parser.add_argument(
        "--track-buffer",
        type=int,
        default=30,
        help="Frames to keep lost tracks alive for re-ID. Default: 30",
    )

    # Frame sampling
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=1,
        help="Process every Nth frame. 1=every frame, 2=every other, etc. Default: 1",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after N frames (useful for testing). Default: process all.",
    )

    # Event detection
    parser.add_argument(
        "--loitering-threshold",
        type=float,
        default=5.0,
        help="Seconds a person must be stationary in a zone to trigger loitering. Default: 5.0",
    )
    parser.add_argument(
        "--loitering-motion-px",
        type=float,
        default=20.0,
        help="Max pixel displacement to consider a person stationary. Default: 20.0",
    )

    # Output
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip writing annotated output video (faster, events-only mode).",
    )
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Also save individual annotated frames as JPEG images.",
    )

    # Misc
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    return parser.parse_args()


def run_pipeline(video_path: str, args) -> dict:
    """Run the pipeline for a single video."""
    from src.pipeline import SurveillancePipeline

    pipeline = SurveillancePipeline(
        video_path=video_path,
        zones_config_path=args.zones,
        output_dir=args.output,
        model_name=args.model,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        track_activation_threshold=args.track_threshold,
        lost_track_buffer=args.track_buffer,
        frame_sample_rate=args.sample_rate,
        loitering_threshold_seconds=args.loitering_threshold,
        loitering_motion_threshold_px=args.loitering_motion_px,
        device=args.device,
        save_video=not args.no_video,
        save_frames=args.save_frames,
        max_frames=args.max_frames,
    )

    return pipeline.run()


def main():
    args = parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger("run")

    # Validate inputs
    for video_path in args.video:
        if not Path(video_path).exists():
            logger.error(f"Video file not found: {video_path}")
            sys.exit(1)

    if not Path(args.zones).exists():
        logger.error(f"Zones config not found: {args.zones}")
        sys.exit(1)

    all_summaries = []

    for video_path in args.video:
        logger.info("=" * 60)
        logger.info(f"Processing: {video_path}")
        logger.info("=" * 60)
        try:
            summary = run_pipeline(video_path, args)
            all_summaries.append(summary)
        except Exception as e:
            logger.error(f"Failed to process {video_path}: {e}", exc_info=args.verbose)

    # Print final summary
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    for s in all_summaries:
        print(f"\nVideo    : {s['video']}")
        print(f"Frames   : {s['frames_processed']}")
        print(f"Events   : {s['total_events']} "
              f"({s['intrusion_events']} intrusions, "
              f"{s['loitering_events']} loitering)")
        print(f"Avg FPS  : {s['avg_processing_fps']:.1f}")
        if s.get("output_video"):
            print(f"Output   : {s['output_video']}")
        print(f"Log JSON : {s['event_log_json']}")
        print(f"Log CSV  : {s['event_log_csv']}")

    # Save combined summary
    summary_path = Path(args.output) / "run_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSummary  : {summary_path}")


if __name__ == "__main__":
    main()
