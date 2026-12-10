"""
Image cropping, bounding-box validation, preprocessing, and evidence storage module.

Keeps the original crop intact alongside the preprocessed image so OCR can compare
or preserve raw evidence without assuming preprocessing always improves accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

import config
from utils import get_logger, normalize_plate_text

logger = get_logger("image_processor")


@dataclass
class PlateCropResult:
    """Container holding the validated bounding box, original crop, and preprocessed crop."""

    bbox: Tuple[int, int, int, int]
    original_crop: Optional[np.ndarray]
    preprocessed_crop: Optional[np.ndarray]
    is_valid: bool
    error: Optional[str] = None


def validate_bbox(
    bbox: Tuple[int, int, int, int],
    frame_shape: Tuple[int, ...],
    min_width: int = 8,
    min_height: int = 8,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Clamp a bounding box `(x1, y1, x2, y2)` to frame boundaries and verify non-trivial size.
    Returns None if the slice would be empty or below minimum dimensions.
    """
    if len(frame_shape) < 2:
        return None
    height, width = frame_shape[:2]
    if width <= 0 or height <= 0:
        return None

    try:
        x1_raw, y1_raw, x2_raw, y2_raw = [int(round(v)) for v in bbox]
    except (TypeError, ValueError):
        return None

    x1 = max(0, min(width - 1, x1_raw))
    y1 = max(0, min(height - 1, y1_raw))
    x2 = max(0, min(width, x2_raw))
    y2 = max(0, min(height, y2_raw))

    if (x2 - x1) < min_width or (y2 - y1) < min_height:
        return None
    return (x1, y1, x2, y2)


def crop_plate(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    padding_px: int = 4,
) -> Optional[np.ndarray]:
    """
    Safely crop a plate region from `frame` with optional pixel padding.
    Returns None when the frame or bounding box is invalid.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None

    validated = validate_bbox(bbox, frame.shape)
    if validated is None:
        return None

    x1, y1, x2, y2 = validated
    height, width = frame.shape[:2]
    pad = max(0, int(padding_px))
    px1 = max(0, x1 - pad)
    py1 = max(0, y1 - pad)
    px2 = min(width, x2 + pad)
    py2 = min(height, y2 + pad)

    crop = frame[py1:py2, px1:px2]
    if crop.size == 0:
        return None
    return crop.copy()


def preprocess_plate_image(
    crop: np.ndarray,
    prep_config: Optional[config.PreprocessingConfig] = None,
) -> np.ndarray:
    """
    Apply configurable preprocessing steps (resize, grayscale, denoise, CLAHE contrast,
    optional adaptive threshold) to improve character readability for OCR.
    """
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        raise ValueError("Cannot preprocess an empty plate crop.")

    cfg = prep_config or config.PreprocessingConfig()
    processed = crop.copy()

    if cfg.resize_enabled:
        h, w = processed.shape[:2]
        target_scale = max(1.0, float(cfg.scale_factor))
        if w < cfg.min_width_px:
            target_scale = max(target_scale, cfg.min_width_px / max(1, w))
        new_w = max(1, int(round(w * target_scale)))
        new_h = max(1, int(round(h * target_scale)))
        processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    if cfg.convert_grayscale and len(processed.shape) == 3:
        processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

    if cfg.denoise:
        if len(processed.shape) == 2:
            processed = cv2.bilateralFilter(processed, d=5, sigmaColor=50, sigmaSpace=50)
        else:
            processed = cv2.bilateralFilter(processed, d=5, sigmaColor=50, sigmaSpace=50)

    if cfg.apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        if len(processed.shape) == 2:
            processed = clahe.apply(processed)
        else:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_chan = clahe.apply(l_chan)
            processed = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    if cfg.apply_threshold:
        gray_for_thresh = (
            processed
            if len(processed.shape) == 2
            else cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        )
        processed = cv2.adaptiveThreshold(
            gray_for_thresh,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            15,
            4,
        )

    return processed


def extract_and_preprocess_plate(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    prep_config: Optional[config.PreprocessingConfig] = None,
    padding_px: int = 4,
) -> PlateCropResult:
    """
    Validate bounding box, extract the original plate crop, and generate the
    preprocessed version while preserving the original crop.
    """
    validated = validate_bbox(bbox, frame.shape if frame is not None else ())
    if validated is None:
        return PlateCropResult(
            bbox=bbox,
            original_crop=None,
            preprocessed_crop=None,
            is_valid=False,
            error="Invalid or out-of-bounds bounding box.",
        )

    original = crop_plate(frame, validated, padding_px=padding_px)
    if original is None:
        return PlateCropResult(
            bbox=validated,
            original_crop=None,
            preprocessed_crop=None,
            is_valid=False,
            error="Failed to extract non-empty crop from frame.",
        )

    try:
        preprocessed = preprocess_plate_image(original, prep_config=prep_config)
    except Exception as exc:
        logger.warning("Preprocessing fallback to original crop: %s", exc)
        preprocessed = original.copy()

    return PlateCropResult(
        bbox=validated,
        original_crop=original,
        preprocessed_crop=preprocessed,
        is_valid=True,
        error=None,
    )


def save_plate_evidence(
    crop: np.ndarray,
    plate_text: str,
    camera_id: str,
    evidence_dir: Path = config.EVIDENCE_DIRECTORY,
) -> Optional[str]:
    """
    Save a cropped plate image locally to `evidence_dir` and return its relative path
    (relative to project root when inside BASE_DIR) for storage in SQLite.
    """
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
        return None

    evidence_dir = Path(evidence_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    safe_plate = normalize_plate_text(plate_text) or "UNREADABLE"
    safe_cam = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in (camera_id or "CAM"))
    timestamp_token = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{timestamp_token}_{safe_cam}_{safe_plate}.jpg"
    target_path = evidence_dir / filename

    try:
        success = cv2.imwrite(str(target_path), crop)
        if not success:
            logger.warning("OpenCV failed to write evidence image to %s", target_path)
            return None
    except Exception as exc:
        logger.error("Error saving evidence image to %s: %s", target_path, exc)
        return None

    try:
        return str(target_path.resolve().relative_to(config.BASE_DIR.resolve())).replace("\\", "/")
    except ValueError:
        return str(target_path)
