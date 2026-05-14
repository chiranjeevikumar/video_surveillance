"""
Unit tests for the surveillance pipeline components.
Run: pytest tests/ -v
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.zones import Zone, Event, EventType, ZoneEventDetector, load_zones_from_config
from src.tracker import Track, _compute_iou


# ─── Zone / Point-in-polygon tests ─────────────────────────────────────────────

class TestZone:
    def _make_square_zone(self):
        return Zone(
            zone_id="z1",
            name="Test Zone",
            polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        )

    def test_point_inside_zone(self):
        zone = self._make_square_zone()
        assert zone.contains_point((200, 200)) is True

    def test_point_outside_zone(self):
        zone = self._make_square_zone()
        assert zone.contains_point((50, 50)) is False
        assert zone.contains_point((350, 200)) is False
        assert zone.contains_point((200, 350)) is False

    def test_point_on_edge(self):
        """Edge cases — should not crash."""
        zone = self._make_square_zone()
        # Just verify it doesn't throw
        zone.contains_point((100, 200))
        zone.contains_point((300, 300))

    def test_irregular_polygon(self):
        """L-shaped zone."""
        zone = Zone(
            zone_id="z2",
            name="L-Shape",
            polygon=[(0, 0), (200, 0), (200, 100), (100, 100), (100, 200), (0, 200)],
        )
        assert zone.contains_point((50, 50)) is True   # top-left arm
        assert zone.contains_point((50, 150)) is True  # bottom-left arm
        assert zone.contains_point((150, 150)) is False  # notch area

    def test_polygon_as_np(self):
        zone = self._make_square_zone()
        arr = zone.polygon_as_np()
        assert arr.dtype == np.int32
        assert arr.shape == (4, 2)


# ─── IoU tests ─────────────────────────────────────────────────────────────────

class TestIoU:
    def test_identical_boxes(self):
        assert _compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)

    def test_no_overlap(self):
        assert _compute_iou((0, 0, 50, 50), (100, 100, 200, 200)) == pytest.approx(0.0)

    def test_partial_overlap(self):
        iou = _compute_iou((0, 0, 100, 100), (50, 50, 150, 150))
        # Overlap = 50x50 = 2500, Union = 10000 + 10000 - 2500 = 17500
        assert iou == pytest.approx(2500 / 17500, abs=1e-4)

    def test_contained_box(self):
        iou = _compute_iou((25, 25, 75, 75), (0, 0, 100, 100))
        # Inner area = 2500, outer area = 10000, IoU = 2500/10000
        assert iou == pytest.approx(0.25, abs=1e-4)


# ─── Track tests ──────────────────────────────────────────────────────────────

class TestTrack:
    def test_center(self):
        t = Track(track_id=1, bbox=(100, 100, 200, 200), confidence=0.9)
        assert t.center == (150.0, 150.0)

    def test_foot_point(self):
        t = Track(track_id=1, bbox=(100, 100, 200, 300), confidence=0.9)
        assert t.foot_point == (150.0, 300.0)

    def test_displacement_insufficient_history(self):
        t = Track(track_id=1, bbox=(0, 0, 50, 100), confidence=0.9)
        assert t.displacement_in_last_n_frames(10) == 0.0

    def test_displacement_stationary(self):
        t = Track(track_id=1, bbox=(0, 0, 50, 100), confidence=0.9)
        for _ in range(30):
            t.center_history.append((25.0, 50.0))  # no movement
        assert t.displacement_in_last_n_frames(30) == pytest.approx(0.0)

    def test_displacement_moving(self):
        t = Track(track_id=1, bbox=(0, 0, 50, 100), confidence=0.9)
        # 10 steps of 10px each → total 100px
        for i in range(10):
            t.center_history.append((float(i * 10), 0.0))
        d = t.displacement_in_last_n_frames(10)
        assert d == pytest.approx(90.0, abs=1.0)  # 9 steps × 10px

    def test_history_capped_at_300(self):
        t = Track(track_id=1, bbox=(0, 0, 50, 100), confidence=0.9)
        for i in range(400):
            t.center_history.append((float(i), 0.0))
            t.update_history()
        assert len(t.center_history) <= 300


# ─── ZoneEventDetector tests ──────────────────────────────────────────────────

class TestZoneEventDetector:
    def _make_detector(self, loitering_secs=3.0, fps=10.0):
        zone = Zone(
            zone_id="z1",
            name="Restricted",
            polygon=[(0, 0), (500, 0), (500, 500), (0, 500)],
        )
        return ZoneEventDetector(
            zones=[zone],
            fps=fps,
            loitering_threshold_seconds=loitering_secs,
            loitering_motion_threshold_px=15.0,
            loitering_check_window_frames=15,
        )

    def _make_track_in_zone(self, track_id=1, stationary=True):
        t = Track(track_id=track_id, bbox=(100, 100, 200, 200), confidence=0.85)
        if stationary:
            for _ in range(50):
                t.center_history.append((150.0, 150.0))
        else:
            for i in range(50):
                t.center_history.append((float(i * 5), float(i * 5)))
        return t

    def test_intrusion_fires_on_entry(self):
        det = self._make_detector()
        track = self._make_track_in_zone()
        events = det.process_frame([track], frame_number=0)
        assert len(events) == 1
        assert events[0].event_type == EventType.INTRUSION

    def test_intrusion_fires_only_once(self):
        det = self._make_detector()
        track = self._make_track_in_zone()
        events_1 = det.process_frame([track], frame_number=0)
        events_2 = det.process_frame([track], frame_number=1)
        events_3 = det.process_frame([track], frame_number=2)
        intrusion_count = sum(
            1 for e in (events_1 + events_2 + events_3)
            if e.event_type == EventType.INTRUSION
        )
        assert intrusion_count == 1

    def test_loitering_fires_after_threshold(self):
        """At 10fps, 3s threshold = 30 frames."""
        det = self._make_detector(loitering_secs=3.0, fps=10.0)
        track = self._make_track_in_zone(stationary=True)

        all_events = []
        for frame in range(35):
            events = det.process_frame([track], frame_number=frame)
            all_events.extend(events)

        loitering = [e for e in all_events if e.event_type == EventType.LOITERING]
        assert len(loitering) == 1
        assert loitering[0].duration_seconds >= 3.0

    def test_no_loitering_when_moving(self):
        det = self._make_detector(loitering_secs=3.0, fps=10.0)
        track = self._make_track_in_zone(stationary=False)

        all_events = []
        for frame in range(50):
            events = det.process_frame([track], frame_number=frame)
            all_events.extend(events)

        loitering = [e for e in all_events if e.event_type == EventType.LOITERING]
        assert len(loitering) == 0

    def test_no_events_outside_zone(self):
        det = self._make_detector()
        t = Track(
            track_id=99,
            bbox=(600, 600, 700, 700),  # outside zone (0–500, 0–500)
            confidence=0.9,
        )
        for _ in range(50):
            t.center_history.append((650.0, 650.0))
        events = det.process_frame([t], frame_number=0)
        assert events == []

    def test_multiple_tracks_multiple_events(self):
        det = self._make_detector()
        t1 = self._make_track_in_zone(track_id=1)
        t2 = self._make_track_in_zone(track_id=2)
        events = det.process_frame([t1, t2], frame_number=0)
        intrusions = [e for e in events if e.event_type == EventType.INTRUSION]
        assert len(intrusions) == 2


# ─── Config loading tests ──────────────────────────────────────────────────────

class TestConfigLoading:
    def test_load_valid_config(self, tmp_path):
        config = {
            "zones": [
                {
                    "id": "z1",
                    "name": "Test",
                    "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
                    "color": [255, 0, 0],
                    "restricted": True,
                }
            ],
            "settings": {"loitering_threshold_seconds": 7.0},
        }
        p = tmp_path / "zones.json"
        p.write_text(json.dumps(config))
        zones, settings = load_zones_from_config(str(p))
        assert len(zones) == 1
        assert zones[0].zone_id == "z1"
        assert settings["loitering_threshold_seconds"] == 7.0

    def test_missing_config_raises(self):
        with pytest.raises(FileNotFoundError):
            load_zones_from_config("/nonexistent/path/zones.json")

    def test_empty_zones_list(self, tmp_path):
        config = {"zones": [], "settings": {}}
        p = tmp_path / "zones.json"
        p.write_text(json.dumps(config))
        zones, settings = load_zones_from_config(str(p))
        assert zones == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
