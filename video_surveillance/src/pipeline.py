"""
Surveillance Pipeline Orchestrator.

Ties together: VideoReader → Detector → Tracker → ZoneEventDetector → Annotator → Writer
Handles: frame sampling, memory management, FPS tracking, error recovery.
"""

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .annotator import FrameAnnotator, VideoWriter
from .detector import PersonDetector
from .tracker import PersonTracker
from .zones import Event, ZoneEventDetector, Zone, load_zones_from_config

logger = logging.getLogger(__name__)


class SurveillancePipeline:
    """
    End-to-end video surveillance pipeline.

    Processing flow (per frame):
        1. Decode frame from video
        2. Detect persons (YOLOv8)
        3. Track across frames (ByteTrack)
        4. Check zone intersections → fire events
        5. Annotate frame with boxes, zones, events
        6. Write to output video
        7. Accumulate event log
    """

    def __init__(
        self,
        video_path: str,
        zones_config_path: str,
        output_dir: str,
        # Detection params
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        # Tracking params
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        # Frame sampling (1 = every frame, 2 = every other, etc.)
        frame_sample_rate: int = 1,
        # Event detection params (can be overridden by zones config)
        loitering_threshold_seconds: float = 5.0,
        loitering_motion_threshold_px: float = 20.0,
        device: Optional[str] = None,
        # Output options
        save_video: bool = True,
        save_frames: bool = False,
        max_frames: Optional[int] = None,
    ):
        self.video_path = video_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frame_sample_rate = frame_sample_rate
        self.save_video = save_video
        self.save_frames = save_frames
        self.max_frames = max_frames

        # Load zones config
        zones, settings = load_zones_from_config(zones_config_path)
        if not zones:
            logger.warning("No zones defined in config — event detection disabled.")

        # Override params with values from config if present
        loitering_threshold_seconds = settings.get(
            "loitering_threshold_seconds", loitering_threshold_seconds
        )
        loitering_motion_threshold_px = settings.get(
            "loitering_motion_threshold_px", loitering_motion_threshold_px
        )
        confidence_threshold = settings.get(
            "confidence_threshold", confidence_threshold
        )

        # Initialise components
        self.detector = PersonDetector(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            device=device,
        )

        # We need FPS before creating tracker/event detector, so open video now
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        logger.info(
            f"Video: {video_path} | {self.frame_width}x{self.frame_height} "
            f"@ {self.fps:.1f}fps | {self.total_frames} frames"
        )

        effective_fps = self.fps / self.frame_sample_rate

        self.tracker = PersonTracker(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            frame_rate=int(effective_fps),
        )

        self.event_detector = ZoneEventDetector(
            zones=zones,
            fps=effective_fps,
            loitering_threshold_seconds=loitering_threshold_seconds,
            loitering_motion_threshold_px=loitering_motion_threshold_px,
        )

        self.annotator = FrameAnnotator(zones=zones)
        self.zones = zones

        # Accumulators
        self.all_events: List[Event] = []
        self._perf_times: List[float] = []

    # ─── Main run method ───────────────────────────────────────────────────────

    def run(self) -> Dict[str, Any]:
        """
        Execute the pipeline on the input video.

        Returns:
            Summary dict with event counts, FPS, output paths
        """
        video_name = Path(self.video_path).stem
        output_video_path = str(self.output_dir / f"{video_name}_annotated.mp4")
        event_log_json = str(self.output_dir / f"{video_name}_events.json")
        event_log_csv = str(self.output_dir / f"{video_name}_events.csv")
        frames_dir = self.output_dir / f"{video_name}_frames"

        if self.save_frames:
            frames_dir.mkdir(exist_ok=True)

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")

        writer: Optional[VideoWriter] = None
        if self.save_video:
            writer = VideoWriter(
                output_video_path,
                fps=self.fps / self.frame_sample_rate,
                frame_size=(self.frame_width, self.frame_height),
            )

        frame_idx = 0
        processed = 0
        recent_fps_times: List[float] = []
        display_fps = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if self.max_frames and frame_idx >= self.max_frames:
                    break

                # Frame sampling
                if frame_idx % self.frame_sample_rate != 0:
                    frame_idx += 1
                    continue

                t_start = time.perf_counter()

                # ── Detection ────────────────────────────────────────────────
                detections = self.detector.detect(frame)

                # ── Tracking ─────────────────────────────────────────────────
                tracks = self.tracker.update(detections, frame)

                # ── Event detection ──────────────────────────────────────────
                new_events = self.event_detector.process_frame(tracks, frame_idx)
                self.all_events.extend(new_events)

                # ── Annotation ───────────────────────────────────────────────
                t_end = time.perf_counter()
                recent_fps_times.append(t_end)
                recent_fps_times = [t for t in recent_fps_times if t_end - t < 2.0]
                if len(recent_fps_times) > 1:
                    display_fps = len(recent_fps_times) / (
                        recent_fps_times[-1] - recent_fps_times[0]
                    )

                annotated = self.annotator.annotate(
                    frame=frame,
                    tracks=tracks,
                    new_events=new_events,
                    frame_number=frame_idx,
                    fps=display_fps,
                )

                # ── Write output ─────────────────────────────────────────────
                if writer:
                    writer.write(annotated)

                if self.save_frames:
                    frame_path = frames_dir / f"frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(frame_path), annotated)

                self._perf_times.append(t_end - t_start)
                processed += 1

                # Progress log every 100 frames
                if processed % 100 == 0:
                    avg_ms = np.mean(self._perf_times[-100:]) * 1000
                    logger.info(
                        f"  Frame {frame_idx}/{self.total_frames} | "
                        f"Tracks: {len(tracks)} | "
                        f"Events: {len(self.all_events)} | "
                        f"Avg proc: {avg_ms:.1f}ms"
                    )

                frame_idx += 1

        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user.")
        finally:
            cap.release()
            if writer:
                writer.release()

        # ── Save event logs ──────────────────────────────────────────────────
        self._save_event_log_json(event_log_json)
        self._save_event_log_csv(event_log_csv)

        # ── Summary ──────────────────────────────────────────────────────────
        avg_proc_ms = float(np.mean(self._perf_times)) * 1000 if self._perf_times else 0
        avg_fps = 1000 / avg_proc_ms if avg_proc_ms > 0 else 0

        summary = {
            "video": self.video_path,
            "frames_processed": processed,
            "total_events": len(self.all_events),
            "intrusion_events": sum(
                1 for e in self.all_events if e.event_type.value == "zone_intrusion"
            ),
            "loitering_events": sum(
                1 for e in self.all_events if e.event_type.value == "loitering"
            ),
            "avg_processing_ms_per_frame": round(avg_proc_ms, 2),
            "avg_processing_fps": round(avg_fps, 2),
            "output_video": output_video_path if self.save_video else None,
            "event_log_json": event_log_json,
            "event_log_csv": event_log_csv,
        }

        logger.info("─" * 60)
        logger.info("Pipeline complete.")
        logger.info(f"  Frames processed : {processed}")
        logger.info(f"  Total events     : {len(self.all_events)}")
        logger.info(f"  Avg FPS          : {avg_fps:.1f}")
        logger.info(f"  Output video     : {output_video_path}")
        logger.info(f"  Event log        : {event_log_json}")
        logger.info("─" * 60)

        return summary

    def _save_event_log_json(self, path: str):
        data = {
            "video": self.video_path,
            "total_events": len(self.all_events),
            "events": [e.to_dict() for e in self.all_events],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Event log (JSON) saved: {path}")

    def _save_event_log_csv(self, path: str):
        if not self.all_events:
            # Write empty CSV with headers
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "event_id", "event_type", "zone_id", "zone_name",
                    "track_id", "frame_number", "timestamp_seconds",
                    "x1", "y1", "x2", "y2", "confidence", "duration_seconds"
                ])
            return

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "event_id", "event_type", "zone_id", "zone_name",
                    "track_id", "frame_number", "timestamp_seconds",
                    "x1", "y1", "x2", "y2", "confidence", "duration_seconds"
                ],
            )
            writer.writeheader()
            for event in self.all_events:
                d = event.to_dict()
                writer.writerow({
                    "event_id": d["event_id"],
                    "event_type": d["event_type"],
                    "zone_id": d["zone_id"],
                    "zone_name": d["zone_name"],
                    "track_id": d["track_id"],
                    "frame_number": d["frame_number"],
                    "timestamp_seconds": d["timestamp_seconds"],
                    "x1": d["bbox"]["x1"],
                    "y1": d["bbox"]["y1"],
                    "x2": d["bbox"]["x2"],
                    "y2": d["bbox"]["y2"],
                    "confidence": d["confidence"],
                    "duration_seconds": d["duration_seconds"],
                })
        logger.info(f"Event log (CSV) saved: {path}")
