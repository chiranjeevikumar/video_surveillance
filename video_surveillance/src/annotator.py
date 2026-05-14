"""
Video annotator — draws bounding boxes, track IDs, zone overlays,
and event banners onto frames.
"""

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .tracker import Track
from .zones import Event, EventType, Zone

logger = logging.getLogger(__name__)

# Color palette for track IDs (cycles through these)
TRACK_COLORS = [
    (0, 255, 0),    # green
    (255, 165, 0),  # orange
    (255, 0, 255),  # magenta
    (0, 255, 255),  # cyan
    (255, 255, 0),  # yellow
    (128, 0, 255),  # purple
    (0, 128, 255),  # light blue
    (255, 128, 0),  # light orange
]

EVENT_COLORS = {
    EventType.INTRUSION: (0, 0, 255),   # red
    EventType.LOITERING: (0, 165, 255), # orange
}


def _get_track_color(track_id: int) -> Tuple[int, int, int]:
    return TRACK_COLORS[track_id % len(TRACK_COLORS)]


class FrameAnnotator:
    """
    Annotates a single frame with:
    - Filled semi-transparent zone polygons with labels
    - Person bounding boxes with track IDs and confidence
    - Event alert banners
    - FPS counter
    """

    def __init__(
        self,
        zones: List[Zone],
        zone_alpha: float = 0.25,
        show_confidence: bool = True,
        show_track_id: bool = True,
        font_scale: float = 0.6,
        bbox_thickness: int = 2,
    ):
        self.zones = zones
        self.zone_alpha = zone_alpha
        self.show_confidence = show_confidence
        self.show_track_id = show_track_id
        self.font_scale = font_scale
        self.bbox_thickness = bbox_thickness
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # Recent events to display as banners (event_id -> frames_remaining)
        self._active_banners: List[Tuple[Event, int]] = []
        self._banner_duration_frames = 90  # show banner for ~3 seconds at 30fps

    def annotate(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        new_events: List[Event],
        frame_number: int,
        fps: float = 0.0,
    ) -> np.ndarray:
        """
        Draw all annotations onto a copy of the frame.

        Args:
            frame: BGR frame
            tracks: Active tracks this frame
            new_events: Events triggered this frame
            frame_number: Current frame index
            fps: Processing FPS to display

        Returns:
            Annotated BGR frame
        """
        out = frame.copy()

        # 1. Draw zone overlays
        self._draw_zones(out)

        # 2. Draw tracks
        for track in tracks:
            self._draw_track(out, track)

        # 3. Register new event banners
        for event in new_events:
            self._active_banners.append(
                (event, self._banner_duration_frames)
            )

        # 4. Draw event banners
        self._draw_banners(out)

        # 5. Decay banner counters
        self._active_banners = [
            (ev, cnt - 1) for ev, cnt in self._active_banners if cnt > 1
        ]

        # 6. FPS counter
        if fps > 0:
            cv2.putText(
                out,
                f"FPS: {fps:.1f}",
                (10, 25),
                self.font,
                0.7,
                (200, 200, 200),
                2,
                cv2.LINE_AA,
            )

        # 7. Frame counter
        cv2.putText(
            out,
            f"Frame: {frame_number}",
            (10, 50),
            self.font,
            0.55,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        return out

    def _draw_zones(self, frame: np.ndarray):
        """Draw semi-transparent filled zones with borders and labels."""
        overlay = frame.copy()
        h, w = frame.shape[:2]

        for zone in self.zones:
            pts = zone.polygon_as_np().reshape((-1, 1, 2))
            color = zone.color

            # Fill
            cv2.fillPoly(overlay, [pts], color)

        cv2.addWeighted(overlay, self.zone_alpha, frame, 1 - self.zone_alpha, 0, frame)

        # Draw borders and labels on top (no transparency)
        for zone in self.zones:
            pts = zone.polygon_as_np().reshape((-1, 1, 2))
            color = zone.color
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

            # Label at centroid
            cx = int(np.mean([p[0] for p in zone.polygon]))
            cy = int(np.mean([p[1] for p in zone.polygon]))
            label = zone.name
            (tw, th), _ = cv2.getTextSize(label, self.font, 0.55, 1)
            cv2.rectangle(
                frame,
                (cx - tw // 2 - 3, cy - th - 3),
                (cx + tw // 2 + 3, cy + 3),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (cx - tw // 2, cy),
                self.font,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    def _draw_track(self, frame: np.ndarray, track: Track):
        """Draw bounding box and label for a track."""
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        color = _get_track_color(track.track_id)

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.bbox_thickness)

        # Label background + text
        parts = []
        if self.show_track_id:
            parts.append(f"ID:{track.track_id}")
        if self.show_confidence:
            parts.append(f"{track.confidence:.2f}")
        label = " ".join(parts)

        (tw, th), _ = cv2.getTextSize(label, self.font, self.font_scale, 1)
        label_y = max(y1 - 5, th + 5)
        cv2.rectangle(
            frame,
            (x1, label_y - th - 4),
            (x1 + tw + 4, label_y + 2),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1 + 2, label_y - 1),
            self.font,
            self.font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Foot point dot (used for zone intersection)
        fx, fy = [int(v) for v in track.foot_point]
        cv2.circle(frame, (fx, fy), 4, color, -1)

    def _draw_banners(self, frame: np.ndarray):
        """Draw event alert banners at the top-right of the frame."""
        h, w = frame.shape[:2]
        banner_h = 32
        banner_w = 340
        x_start = w - banner_w - 10

        for i, (event, frames_left) in enumerate(self._active_banners[:5]):
            y_start = 10 + i * (banner_h + 5)
            alpha = min(1.0, frames_left / 20.0)  # fade out near end

            color = EVENT_COLORS.get(event.event_type, (100, 100, 100))
            overlay = frame.copy()
            cv2.rectangle(
                overlay,
                (x_start, y_start),
                (x_start + banner_w, y_start + banner_h),
                color,
                -1,
            )
            cv2.addWeighted(overlay, alpha * 0.75, frame, 1 - alpha * 0.75, 0, frame)

            icon = "⚠" if event.event_type == EventType.INTRUSION else "⏱"
            label = (
                f"{event.event_type.value.upper()} | "
                f"ID:{event.track_id} | {event.zone_name}"
            )
            cv2.putText(
                frame,
                label,
                (x_start + 6, y_start + banner_h - 9),
                self.font,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )


class VideoWriter:
    """Manages writing annotated frames to an output video file."""

    def __init__(self, output_path: str, fps: float, frame_size: Tuple[int, int]):
        """
        Args:
            output_path: Path to output .mp4 file
            fps: Output video FPS
            frame_size: (width, height)
        """
        self.output_path = output_path
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot open video writer at {output_path}")
        logger.info(f"Video writer opened: {output_path} @ {fps:.1f}fps {frame_size}")

    def write(self, frame: np.ndarray):
        self._writer.write(frame)

    def release(self):
        self._writer.release()
        logger.info(f"Video writer closed: {self.output_path}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()
