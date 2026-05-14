"""
Person Detector using YOLOv8.
Handles detection with GPU/CPU awareness and batching.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Single person detection result."""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class PersonDetector:
    """
    YOLOv8-based person detector.

    Model choice rationale:
    - YOLOv8n/s: best speed/accuracy trade-off for real-time surveillance
    - Single-stage detector avoids two-stage overhead of Faster R-CNN
    - Pre-trained on COCO includes 'person' class (class_id=0)
    - Alternatives considered: YOLOv5 (older), RT-DETR (heavier), Faster R-CNN (slower)
    """

    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.4,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device or self._select_device()
        self.model = self._load_model()

    def _select_device(self) -> str:
        """Auto-select GPU if available, else CPU."""
        try:
            import torch
            if torch.cuda.is_available():
                logger.info("GPU detected — using CUDA for inference.")
                return "cuda"
            elif torch.backends.mps.is_available():
                logger.info("Apple MPS detected — using MPS for inference.")
                return "mps"
        except ImportError:
            pass
        logger.info("No GPU found — using CPU for inference.")
        return "cpu"

    def _load_model(self):
        """Load YOLOv8 model. Downloads weights on first run."""
        try:
            from ultralytics import YOLO
            logger.info(f"Loading {self.model_name} on {self.device}...")
            model = YOLO(self.model_name)
            model.to(self.device)
            return model
        except ImportError as e:
            raise ImportError(
                "ultralytics not installed. Run: pip install ultralytics"
            ) from e

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run detection on a single frame.

        Args:
            frame: BGR image as numpy array (H, W, 3)

        Returns:
            List of Detection objects for persons only
        """
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                detections.append(
                    Detection(
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        confidence=conf,
                        class_id=cls_id,
                        class_name="person",
                    )
                )
        return detections

    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """
        Batch detection for efficiency on GPU.

        Args:
            frames: List of BGR frames

        Returns:
            List of detection lists, one per frame
        """
        if not frames:
            return []

        results = self.model(
            frames,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
        )

        all_detections = []
        for result in results:
            detections = []
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    detections.append(
                        Detection(
                            bbox=(float(x1), float(y1), float(x2), float(y2)),
                            confidence=conf,
                            class_id=cls_id,
                            class_name="person",
                        )
                    )
            all_detections.append(detections)
        return all_detections
