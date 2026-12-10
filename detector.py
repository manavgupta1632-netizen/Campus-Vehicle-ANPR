"""
YOLO license plate detection module.

Loads a plate-specific Ultralytics YOLO model (default: models/license_plate_detector.pt),
runs inference on images or video frames, extracts bounding boxes and confidences, and
draws annotated overlays. Never silently substitutes a general vehicle detector.
"""

from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from utils import get_logger, get_process_memory_mb

logger = get_logger("detector")
_DETECTOR_LOCK = threading.RLock()


class DetectorError(RuntimeError):
    """Base exception for license plate detector initialization or inference issues."""


class ModelNotFoundError(DetectorError):
    """Raised when the configured plate-specific YOLO weights file does not exist."""


@dataclass(frozen=True)
class PlateDetection:
    """Structured detection result for a single license plate candidate."""

    bbox: Tuple[int, int, int, int]
    detection_confidence: float
    class_id: Optional[int] = None
    class_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": self.bbox,
            "detection_confidence": self.detection_confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


def select_compute_device() -> str:
    """Automatically select CUDA GPU when available, otherwise fall back to CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def get_model_status(model_path: Optional[Path] = None) -> Dict[str, Any]:
    """Check whether the configured plate-specific YOLO weights file is present."""
    resolved = Path(model_path) if model_path is not None else config.MODEL_PATH
    if not resolved.is_absolute():
        resolved = config.BASE_DIR / resolved

    exists = resolved.is_file()
    size_mb = round(resolved.stat().st_size / (1024 * 1024), 2) if exists else 0.0
    return {
        "model_path": str(resolved),
        "exists": exists,
        "size_mb": size_mb,
        "device": select_compute_device(),
    }


def load_detector(model_path: Optional[Path | str] = None) -> Any:
    """
    Load the configured plate-specific YOLO model.

    Raises ModelNotFoundError with setup instructions if the weights file is missing.
    """
    resolved = Path(model_path) if model_path is not None else config.MODEL_PATH
    if not resolved.is_absolute():
        resolved = config.BASE_DIR / resolved

    if not resolved.is_file():
        message = (
            f"Plate-specific YOLO model not found at '{resolved}'. "
            "A general-purpose YOLO model cannot be substituted. "
            "Follow models/README.md to download a license-plate YOLO model "
            "(for example Koushim/yolov8-license-plate-detection) and save it as "
            "models/license_plate_detector.pt."
        )
        logger.error(message)
        raise ModelNotFoundError(message)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        msg = "Ultralytics package is not installed. Run: pip install -r requirements.txt"
        logger.error(msg)
        raise DetectorError(msg) from exc

    try:
        with _DETECTOR_LOCK:
            device = select_compute_device()
            model = YOLO(str(resolved))
            logger.info(
                "Loaded YOLO license plate detector from %s (device=%s, rss_mb=%s)",
                resolved,
                device,
                get_process_memory_mb(),
            )
            return model
    except Exception as exc:
        msg = f"Failed to load YOLO weights from '{resolved}': {exc}"
        logger.exception(msg)
        raise DetectorError(msg) from exc


def detect_plates(
    image: np.ndarray,
    detector: Any = None,
    confidence_threshold: float = config.YOLO_CONFIDENCE,
    model_path: Optional[Path | str] = None,
    imgsz: Optional[int] = config.YOLO_IMAGE_SIZE,
) -> List[PlateDetection]:
    """
    Run license plate detection on an image or video frame.

    Args:
        image: BGR image array (H, W, C).
        detector: Preloaded Ultralytics YOLO model (loaded if None).
        confidence_threshold: Minimum YOLO confidence score (0.0 - 1.0).
        model_path: Optional path used if `detector` is None.
        imgsz: Optional YOLO inference image size (coordinates are mapped back to `image`).

    Returns:
        List of PlateDetection objects sorted by confidence descending.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image for plate detection is empty or invalid.")

    active_detector = detector if detector is not None else load_detector(model_path)
    device = select_compute_device()

    predict_kwargs: Dict[str, Any] = {
        "source": image,
        "conf": float(confidence_threshold),
        "device": device,
        "verbose": False,
    }
    if imgsz is not None:
        try:
            sig = inspect.signature(active_detector.predict)
            if "imgsz" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                predict_kwargs["imgsz"] = int(imgsz)
        except (TypeError, ValueError):
            pass

    try:
        with _DETECTOR_LOCK:
            results = active_detector.predict(**predict_kwargs)
    except Exception as exc:
        msg = f"YOLO inference failed: {exc}"
        logger.exception(msg)
        raise DetectorError(msg) from exc

    detections: List[PlateDetection] = []
    if not results:
        return detections

    result = results[0]
    boxes = getattr(result, "boxes", None)
    names = getattr(result, "names", {}) or {}
    if boxes is None:
        return detections

    height, width = image.shape[:2]
    xyxy_list = boxes.xyxy.tolist() if hasattr(boxes.xyxy, "tolist") else list(boxes.xyxy)
    conf_list = boxes.conf.tolist() if hasattr(boxes.conf, "tolist") else list(boxes.conf)
    cls_attr = getattr(boxes, "cls", None)
    cls_list = (
        cls_attr.tolist()
        if cls_attr is not None and hasattr(cls_attr, "tolist")
        else [None] * len(xyxy_list)
    )

    for coords, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
        conf_float = float(conf_val)
        if conf_float < float(confidence_threshold):
            continue

        x1 = max(0, min(width - 1, int(round(coords[0]))))
        y1 = max(0, min(height - 1, int(round(coords[1]))))
        x2 = max(0, min(width, int(round(coords[2]))))
        y2 = max(0, min(height, int(round(coords[3]))))
        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(cls_val) if cls_val is not None else None
        class_name = str(names.get(class_id, "license_plate")) if class_id is not None else "license_plate"

        detections.append(
            PlateDetection(
                bbox=(x1, y1, x2, y2),
                detection_confidence=round(conf_float, 4),
                class_id=class_id,
                class_name=class_name,
            )
        )

    detections.sort(key=lambda d: d.detection_confidence, reverse=True)
    return detections


def draw_detections(
    image: np.ndarray,
    detections: Sequence[PlateDetection],
    plate_labels: Optional[Sequence[Optional[str]]] = None,
    box_color: Tuple[int, int, int] = (34, 197, 94),
) -> np.ndarray:
    """
    Draw bounding boxes, confidence percentages, and optional plate labels on a copy of `image`.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Cannot draw detections on an empty image.")

    annotated = image.copy()
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

        conf_pct = f"{det.detection_confidence * 100:.1f}%"
        plate_text = plate_labels[idx] if plate_labels and idx < len(plate_labels) else None
        label = f"{plate_text} ({conf_pct})" if plate_text else f"Plate {conf_pct}"

        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y1 = max(0, y1 - text_h - baseline - 8)
        label_y2 = max(text_h + baseline + 8, y1)
        label_x2 = min(annotated.shape[1], x1 + text_w + 10)

        cv2.rectangle(annotated, (x1, label_y1), (label_x2, label_y2), box_color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (15, 23, 42),
            2,
            cv2.LINE_AA,
        )

    return annotated
