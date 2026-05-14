"""
Zone-based event detection.

Handles:
- Zone definition (polygon coordinates from config)
- Point-in-polygon intersection using ray casting
- Zone intrusion detection (person enters restricted area)
- Loitering detection (person stationary in zone beyond threshold)
- Event deduplication and state management
"""

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .tracker import Track

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    INTRUSION = "zone_intrusion"
    LOITERING = "loitering"


@dataclass
class Zone:
    """A polygonal zone of interest."""
    zone_id: str
    name: str
    polygon: List[Tuple[float, float]]  # list of (x, y) vertices
    color: Tuple[int, int, int] = (0, 0, 255)  # BGR for OpenCV
    restricted: bool = True

    def contains_point(self, point: Tuple[float, float]) -> bool:
        """
        Ray-casting algorithm for point-in-polygon test.
        Robust against edge cases (vertices, horizontal edges).
        """
        x, y = point
        n = len(self.polygon)
        inside = False
        px, py = self.polygon[-1]
        for qx, qy in self.polygon:
            if ((py > y) != (qy > y)) and (
                x < (qx - px) * (y - py) / (qy - py + 1e-10) + px
            ):
                inside = not inside
            px, py = qx, qy
        return inside

    def polygon_as_np(self) -> np.ndarray:
        """Return polygon as numpy int32 array for cv2.polylines."""
        return np.array(self.polygon, dtype=np.int32)


@dataclass
class Event:
    """A detected surveillance event."""
    event_id: str
    event_type: EventType
    zone_id: str
    zone_name: str
    track_id: int
    frame_number: int
    timestamp_seconds: float
    bbox: Tuple[float, float, float, float]
    confidence: float
    duration_seconds: Optional[float] = None  # for loitering
    extra: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "zone_id": self.zone_id,
            "zone_name": self.zone_name,
            "track_id": self.track_id,
            "frame_number": self.frame_number,
            "timestamp_seconds": round(self.timestamp_seconds, 3),
            "bbox": {
                "x1": round(self.bbox[0], 1),
                "y1": round(self.bbox[1], 1),
                "x2": round(self.bbox[2], 1),
                "y2": round(self.bbox[3], 1),
            },
            "confidence": round(self.confidence, 3),
            "duration_seconds": (
                round(self.duration_seconds, 2) if self.duration_seconds else None
            ),
        }


class ZoneEventDetector:
    """
    Manages zones and detects intrusion / loitering events.

    State management:
    - Tracks which (track_id, zone_id) pairs are active intrusions
    - Tracks entry time per (track_id, zone_id) for loitering timing
    - Deduplicates events so each entry triggers only one intrusion event
    - Loitering fires once per entry (not every frame)
    """

    def __init__(
        self,
        zones: List[Zone],
        fps: float = 30.0,
        loitering_threshold_seconds: float = 5.0,
        loitering_motion_threshold_px: float = 20.0,
        loitering_check_window_frames: int = 30,
        dedup_cooldown_seconds: float = 3.0,
    ):
        self.zones = {z.zone_id: z for z in zones}
        self.fps = fps
        self.loitering_threshold_seconds = loitering_threshold_seconds
        self.loitering_motion_threshold_px = loitering_motion_threshold_px
        self.loitering_check_window_frames = loitering_check_window_frames
        self.dedup_cooldown_seconds = dedup_cooldown_seconds

        # (track_id, zone_id) -> frame_number of entry
        self._zone_entry_frames: Dict[Tuple[int, str], int] = {}
        # (track_id, zone_id) -> True once intrusion event fired
        self._intrusion_fired: Dict[Tuple[int, str], bool] = {}
        # (track_id, zone_id) -> True once loitering event fired
        self._loitering_fired: Dict[Tuple[int, str], bool] = {}
        # event counter for unique IDs
        self._event_counter = 0

    def _next_event_id(self) -> str:
        self._event_counter += 1
        return f"EVT_{self._event_counter:05d}"

    def process_frame(
        self, tracks: List[Track], frame_number: int
    ) -> List[Event]:
        """
        Process a list of tracks for the current frame and return new events.

        Args:
            tracks: Active tracks in this frame
            frame_number: Current frame index

        Returns:
            List of newly triggered events (may be empty)
        """
        events = []
        active_keys = set()

        for track in tracks:
            foot = track.foot_point  # use foot point for more accurate zone check

            for zone_id, zone in self.zones.items():
                key = (track.track_id, zone_id)

                if zone.contains_point(foot):
                    active_keys.add(key)

                    # ── Intrusion ──────────────────────────────────────────
                    if key not in self._zone_entry_frames:
                        # Fresh entry
                        self._zone_entry_frames[key] = frame_number
                        self._intrusion_fired[key] = False
                        self._loitering_fired[key] = False

                    if not self._intrusion_fired.get(key, False):
                        events.append(
                            Event(
                                event_id=self._next_event_id(),
                                event_type=EventType.INTRUSION,
                                zone_id=zone_id,
                                zone_name=zone.name,
                                track_id=track.track_id,
                                frame_number=frame_number,
                                timestamp_seconds=frame_number / self.fps,
                                bbox=track.bbox,
                                confidence=track.confidence,
                            )
                        )
                        self._intrusion_fired[key] = True
                        logger.info(
                            f"[INTRUSION] Track {track.track_id} entered "
                            f"zone '{zone.name}' at frame {frame_number}"
                        )

                    # ── Loitering ──────────────────────────────────────────
                    if not self._loitering_fired.get(key, False):
                        entry_frame = self._zone_entry_frames[key]
                        frames_in_zone = frame_number - entry_frame
                        seconds_in_zone = frames_in_zone / self.fps

                        if seconds_in_zone >= self.loitering_threshold_seconds:
                            # Check if the person is actually stationary
                            displacement = track.displacement_in_last_n_frames(
                                self.loitering_check_window_frames
                            )
                            if displacement <= self.loitering_motion_threshold_px:
                                events.append(
                                    Event(
                                        event_id=self._next_event_id(),
                                        event_type=EventType.LOITERING,
                                        zone_id=zone_id,
                                        zone_name=zone.name,
                                        track_id=track.track_id,
                                        frame_number=frame_number,
                                        timestamp_seconds=frame_number / self.fps,
                                        bbox=track.bbox,
                                        confidence=track.confidence,
                                        duration_seconds=seconds_in_zone,
                                    )
                                )
                                self._loitering_fired[key] = True
                                logger.info(
                                    f"[LOITERING] Track {track.track_id} loitering "
                                    f"in zone '{zone.name}' for "
                                    f"{seconds_in_zone:.1f}s (frame {frame_number})"
                                )

        # Clean up state for tracks that have left the zone
        # (allows re-entry detection after cooldown)
        to_remove = []
        for key in self._zone_entry_frames:
            if key not in active_keys:
                entry_frame = self._zone_entry_frames[key]
                frames_absent = frame_number - entry_frame
                if frames_absent > self.dedup_cooldown_seconds * self.fps:
                    to_remove.append(key)

        for key in to_remove:
            self._zone_entry_frames.pop(key, None)
            self._intrusion_fired.pop(key, None)
            self._loitering_fired.pop(key, None)

        return events


# ─── Config loading ────────────────────────────────────────────────────────────

def load_zones_from_config(config_path: str) -> Tuple[List[Zone], dict]:
    """
    Load zone definitions and pipeline configuration from a JSON file.

    Expected JSON structure:
    {
        "zones": [
            {
                "id": "zone_1",
                "name": "Restricted Entry",
                "polygon": [[100, 200], [300, 200], [300, 400], [100, 400]],
                "color": [0, 0, 255],
                "restricted": true
            }
        ],
        "settings": {
            "loitering_threshold_seconds": 5.0,
            "loitering_motion_threshold_px": 20.0,
            "confidence_threshold": 0.4
        }
    }
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Zone config not found: {config_path}")

    with open(path, "r") as f:
        config = json.load(f)

    zones = []
    for z in config.get("zones", []):
        polygon = [tuple(pt) for pt in z["polygon"]]
        color = tuple(z.get("color", [0, 0, 255]))
        zones.append(
            Zone(
                zone_id=z["id"],
                name=z["name"],
                polygon=polygon,
                color=color,
                restricted=z.get("restricted", True),
            )
        )

    logger.info(f"Loaded {len(zones)} zone(s) from {config_path}")
    return zones, config.get("settings", {})
