"""
Video Surveillance Pipeline
Detection | Tracking | Zone-Based Event Recognition
"""

from .detector import PersonDetector, Detection
from .tracker import PersonTracker, Track
from .zones import Zone, Event, EventType, ZoneEventDetector, load_zones_from_config
from .annotator import FrameAnnotator, VideoWriter
from .pipeline import SurveillancePipeline

__all__ = [
    "PersonDetector",
    "Detection",
    "PersonTracker",
    "Track",
    "Zone",
    "Event",
    "EventType",
    "ZoneEventDetector",
    "load_zones_from_config",
    "FrameAnnotator",
    "VideoWriter",
    "SurveillancePipeline",
]
