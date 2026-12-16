"""
OCR module using EasyOCR for extracting registration text from cropped plate images.

The EasyOCR Reader is initialized once and cached for reuse across frames. Both the
raw OCR text and the normalized alphanumeric string are retained for debugging and
manual review.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from detector import select_compute_device
from utils import (AUTO_CONFIRM_PREFIXES, INDIAN_STANDARD_PATTERN, get_logger,
                   get_process_memory_mb, normalize_plate_text)

logger = get_logger("ocr")
_OCR_LOCK = threading.RLock()

_CACHED_OCR_READER: Any = None
_CACHED_LANGUAGES: Optional[Tuple[str, ...]] = None


class OCRError(RuntimeError):
    """Raised when the OCR engine fails to initialize."""


def get_ocr_reader(
    languages: Sequence[str] = ("en",),
    use_gpu: Optional[bool] = None,
    force_reload: bool = False,
) -> Any:
    """
    Initialize and cache a single EasyOCR Reader instance rather than recreating it per frame.
    """
    global _CACHED_OCR_READER, _CACHED_LANGUAGES

    lang_tuple = tuple(languages)
    with _OCR_LOCK:
        if (
            not force_reload
            and _CACHED_OCR_READER is not None
            and _CACHED_LANGUAGES == lang_tuple
        ):
            return _CACHED_OCR_READER

        try:
            import easyocr
        except ImportError as exc:
            msg = "EasyOCR package is not installed. Run: pip install -r requirements.txt"
            logger.error(msg)
            raise OCRError(msg) from exc

        gpu_enabled = (select_compute_device() == "cuda") if use_gpu is None else bool(use_gpu)
        try:
            logger.info("Initializing EasyOCR reader (languages=%s, gpu=%s)...", lang_tuple, gpu_enabled)
            _CACHED_OCR_READER = easyocr.Reader(list(lang_tuple), gpu=gpu_enabled, verbose=False)
            _CACHED_LANGUAGES = lang_tuple
            logger.info("EasyOCR reader ready (rss_mb=%s)", get_process_memory_mb())
            return _CACHED_OCR_READER
        except Exception as exc:
            msg = f"Failed to initialize EasyOCR reader: {exc}"
            logger.exception(msg)
            raise OCRError(msg) from exc


def _sort_ocr_detections(detections: List[Any]) -> List[Any]:
    """
    Sort multiple EasyOCR text boxes in natural reading order (top-to-bottom, left-to-right)
    so two-line plates are concatenated consistently.
    """
    if len(detections) <= 1:
        return detections

    def sort_key(item: Any) -> Tuple[int, float]:
        bbox = item[0]
        if not bbox or len(bbox) < 4:
            return (0, 0.0)
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        min_x = float(min(xs))
        center_y = float(sum(ys)) / len(ys)
        height = max(1.0, float(max(ys) - min(ys)))
        row_band = int(center_y / max(10.0, height * 0.7))
        return (row_band, min_x)

    return sorted(detections, key=sort_key)


def _extract_from_easyocr_output(raw_results: Sequence[Any]) -> Dict[str, Any]:
    """Convert raw EasyOCR `readtext` tuples into structured text and confidence values."""
    if not raw_results:
        return {
            "raw_text": "",
            "normalized_text": "",
            "ocr_confidence": 0.0,
            "segments": [],
        }

    ordered = _sort_ocr_detections(list(raw_results))
    raw_parts: List[str] = []
    segments: List[Dict[str, Any]] = []
    weighted_conf_sum = 0.0
    total_chars = 0

    for item in ordered:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        bbox, text, conf = item[0], str(item[1] or ""), float(item[2] or 0.0)
        clean_part = text.strip()
        if not clean_part:
            continue
        raw_parts.append(clean_part)
        norm_part = normalize_plate_text(clean_part)
        weight = max(1, len(norm_part) or len(clean_part))
        weighted_conf_sum += conf * weight
        total_chars += weight
        segments.append(
            {
                "raw_text": clean_part,
                "normalized_text": norm_part,
                "confidence": round(conf, 4),
                "bbox": bbox,
            }
        )

    raw_joined = " ".join(raw_parts).strip()
    normalized_joined = normalize_plate_text(raw_joined)
    avg_confidence = round(weighted_conf_sum / total_chars, 4) if total_chars > 0 else 0.0

    return {
        "raw_text": raw_joined,
        "normalized_text": normalized_joined,
        "ocr_confidence": avg_confidence,
        "segments": segments,
    }


def recognize_plate_text(
    plate_image: np.ndarray,
    reader: Any = None,
    original_crop: Optional[np.ndarray] = None,
    retry_threshold: float = 0.50,
) -> Dict[str, Any]:
    """
    Run EasyOCR on a cropped plate image and return structured text & confidence.

    If `original_crop` is also provided and the primary `plate_image` yields empty text
    or very low confidence, compares against `original_crop` and keeps the stronger reading.
    """
    if plate_image is None or not isinstance(plate_image, np.ndarray) or plate_image.size == 0:
        return {
            "raw_text": "",
            "normalized_text": "",
            "ocr_confidence": 0.0,
            "segments": [],
            "error": "Empty crop image passed to OCR.",
        }

    try:
        active_reader = reader if reader is not None else get_ocr_reader()
    except OCRError as exc:
        return {
            "raw_text": "",
            "normalized_text": "",
            "ocr_confidence": 0.0,
            "segments": [],
            "error": str(exc),
        }

    def _run_single(img: np.ndarray) -> Dict[str, Any]:
        with _OCR_LOCK:
            raw_results = active_reader.readtext(img, detail=1, paragraph=False)
        return _extract_from_easyocr_output(raw_results)

    try:
        primary = _run_single(plate_image)
    except Exception as exc:
        logger.exception("OCR inference error on primary crop: %s", exc)
        return {
            "raw_text": "",
            "normalized_text": "",
            "ocr_confidence": 0.0,
            "segments": [],
            "error": f"OCR inference failed: {exc}",
        }

    # Optional fallback/comparison with original crop when preprocessing underperforms
    if original_crop is not None and isinstance(original_crop, np.ndarray) and original_crop.size > 0:
        if not primary["normalized_text"] or primary["ocr_confidence"] < retry_threshold:
            try:
                fallback = _run_single(original_crop)
                if fallback["normalized_text"] and (
                    not primary["normalized_text"]
                    or fallback["ocr_confidence"] > primary["ocr_confidence"]
                ):
                    primary = fallback
            except Exception as exc:
                logger.warning("OCR comparison on original crop failed: %s", exc)

    return primary


def district_suggestion(text, crop, reader, mode="indian"):
    """Re-read only a malformed district field. Never change the primary result."""
    if (mode != "indian" or not 7 <= len(text) <= 11 or text[:2] not in AUTO_CONFIRM_PREFIXES
            or INDIAN_STANDARD_PATTERN.fullmatch(text) or not text[-4:].isdigit()
            or not callable(getattr(reader, "recognize", None)) or crop is None or not crop.size):
        return None
    # A fourth character can be either the first series letter or a second digit.
    # Prefer two digits for digit-like shapes, and leave confirmation to the reviewer.
    length = 2 if len(text) >= 8 and text[3] in "0123456789OIZSB" else 1
    end = 2 + length
    if not INDIAN_STANDARD_PATTERN.fullmatch(text[:2] + "0" * length + text[end:]):
        return None
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        h, w = gray.shape
        mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        boxes = sorted((x, y, x + dx, y + dy) for x, y, dx, dy, _ in stats
                       if .25 * h < dy < .84 * h and .01 * w < dx < .19 * w)
        if len(boxes) != len(text) or any(a[2] > b[0] for a, b in zip(boxes, boxes[1:])):
            return None
        top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
        if bottom - top > .85 * h:
            return None
        region = gray[top:bottom, boxes[2][0]:boxes[end - 1][2]]
        width = max(1, round(region.shape[1] * 48 / region.shape[0]))
        region = cv2.resize(region, (width, 48))
        region = cv2.copyMakeBorder(region, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
        with _OCR_LOCK:
            digits = "".join(reader.recognize(region, detail=0, allowlist="0123456789"))
        if len(digits) == length and digits.isascii() and digits.isdigit():
            return text[:2] + digits + text[end:]
    except Exception:
        logger.exception("Optional district re-read failed")
    return None
