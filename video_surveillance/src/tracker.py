"""
Person Tracker using ByteTrack.

Tracker choice rationale:
- ByteTrack: state-of-the-art MOTA on MOT benchmarks, robust under occlusion
- Does NOT require ReID embeddings (unlike DeepSORT), making it faster
- Handles low-confidence detections via two-round association
- Alternatives considered:
    * DeepSORT: needs ReID model (extra latency), prone to ID switches in crowds
    * SORT: simple but high ID switch rate on occlusion
    * StrongSORT: better ReID but heavier
- ByteTrack chosen for best speed/accuracy/simplicity trade-off
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .detector import Detection

logger = logging.getLogger(__name__)


@dataclass
class Track:
    """Represents a tracked person across frames."""
    track_id: int
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    is_confirmed: bool = True
    frames_seen: int = 1
    # History of bounding box centers for velocity/loitering analysis
    center_history: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def foot_point(self) -> Tuple[float, float]:
        """Bottom-center of bbox — more stable for zone intersection."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)

    def update_history(self):
        """Append current center to history (used for loitering detection)."""
        self.center_history.append(self.center)
        # Keep only last 300 frames of history to manage memory
        if len(self.center_history) > 300:
            self.center_history = self.center_history[-300:]

    def displacement_in_last_n_frames(self, n: int) -> float:
        """
        Compute total displacement over last n frames.
        Used to classify a person as 'stationary' for loitering detection.
        """
        if len(self.center_history) < 2:
            return 0.0
        history = self.center_history[-n:]
        if len(history) < 2:
            return 0.0
        total = 0.0
        for i in range(1, len(history)):
            dx = history[i][0] - history[i - 1][0]
            dy = history[i][1] - history[i - 1][1]
            total += (dx ** 2 + dy ** 2) ** 0.5
        return total


class PersonTracker:
    """
    ByteTrack-based multi-object tracker wrapping the supervision library.
    Falls back to a simple IoU tracker if supervision is unavailable.
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: int = 30,
    ):
        self.track_activation_threshold = track_activation_threshold
        self.lost_track_buffer = lost_track_buffer
        self.minimum_matching_threshold = minimum_matching_threshold
        self.frame_rate = frame_rate
        self._tracker = self._init_tracker()
        # track_id -> Track state for history management
        self._track_states: Dict[int, Track] = {}

    def _init_tracker(self):
        """Initialize ByteTrack via supervision library."""
        try:
            import supervision as sv
            tracker = sv.ByteTracker(
                track_activation_threshold=self.track_activation_threshold,
                lost_track_buffer=self.lost_track_buffer,
                minimum_matching_threshold=self.minimum_matching_threshold,
                frame_rate=self.frame_rate,
            )
            logger.info("ByteTrack initialized via supervision.")
            return tracker
        except ImportError:
            logger.warning(
                "supervision not installed — falling back to IoU tracker. "
                "Install with: pip install supervision"
            )
            return None

    def update(
        self, detections: List[Detection], frame: np.ndarray
    ) -> List[Track]:
        """
        Update tracker with new detections for the current frame.

        Args:
            detections: List of Detection objects from the detector
            frame: Current video frame (for ReID if needed)

        Returns:
            List of active Track objects with unique IDs
        """
        if self._tracker is not None:
            return self._update_bytetrack(detections, frame)
        else:
            return self._update_iou_fallback(detections)

    def _update_bytetrack(
        self, detections: List[Detection], frame: np.ndarray
    ) -> List[Track]:
        import supervision as sv

        if not detections:
            # Still update tracker with empty detections to age out lost tracks
            empty = sv.Detections.empty()
            tracked = self._tracker.update_with_detections(empty)
            return []

        # Convert to supervision Detections format
        bboxes = np.array([d.bbox for d in detections], dtype=np.float32)
        confidences = np.array([d.confidence for d in detections], dtype=np.float32)
        class_ids = np.array([d.class_id for d in detections], dtype=int)

        sv_detections = sv.Detections(
            xyxy=bboxes,
            confidence=confidences,
            class_id=class_ids,
        )

        tracked = self._tracker.update_with_detections(sv_detections)
        return self._build_tracks(tracked)

    def _build_tracks(self, tracked_detections) -> List[Track]:
        """Convert supervision tracked detections to Track objects."""
        tracks = []
        if tracked_detections is None or len(tracked_detections) == 0:
            return tracks

        tracker_ids = tracked_detections.tracker_id
        if tracker_ids is None:
            return tracks

        for i, track_id in enumerate(tracker_ids):
            bbox = tuple(tracked_detections.xyxy[i].tolist())
            conf = (
                float(tracked_detections.confidence[i])
                if tracked_detections.confidence is not None
                else 0.5
            )

            # Update or create track state
            if track_id not in self._track_states:
                self._track_states[track_id] = Track(
                    track_id=int(track_id),
                    bbox=bbox,
                    confidence=conf,
                )
            else:
                state = self._track_states[track_id]
                state.bbox = bbox
                state.confidence = conf
                state.frames_seen += 1

            state = self._track_states[track_id]
            state.update_history()
            tracks.append(state)

        return tracks

    def _update_iou_fallback(self, detections: List[Detection]) -> List[Track]:
        """
        Simple IoU-based fallback tracker when supervision is unavailable.
        Not as robust as ByteTrack but functional for demos.
        """
        # Assign IDs greedily by IoU with previous frame tracks
        if not hasattr(self, "_next_id"):
            self._next_id = 1
            self._prev_tracks: List[Track] = []

        if not detections:
            self._prev_tracks = []
            return []

        new_tracks = []
        used_prev = set()

        for det in detections:
            best_iou = 0.3  # minimum IoU threshold
            best_prev = None
            for j, prev in enumerate(self._prev_tracks):
                if j in used_prev:
                    continue
                iou = _compute_iou(det.bbox, prev.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_prev = j

            if best_prev is not None:
                used_prev.add(best_prev)
                prev_track = self._prev_tracks[best_prev]
                track_id = prev_track.track_id
                if track_id not in self._track_states:
                    self._track_states[track_id] = Track(
                        track_id=track_id, bbox=det.bbox, confidence=det.confidence
                    )
                state = self._track_states[track_id]
                state.bbox = det.bbox
                state.confidence = det.confidence
                state.frames_seen += 1
            else:
                track_id = self._next_id
                self._next_id += 1
                self._track_states[track_id] = Track(
                    track_id=track_id, bbox=det.bbox, confidence=det.confidence
                )

            state = self._track_states[track_id]
            state.update_history()
            new_tracks.append(state)

        self._prev_tracks = new_tracks
        return new_tracks


def _compute_iou(
    bbox1: Tuple[float, float, float, float],
    bbox2: Tuple[float, float, float, float],
) -> float:
    """Compute intersection-over-union between two bounding boxes."""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter_area == 0:
        return 0.0

    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union_area = area1 + area2 - inter_area
    return inter_area / union_area if union_area > 0 else 0.0
