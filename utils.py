"""
Shared logging, timestamp, text normalization, registration validation, and retention utilities.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, List, Optional

import config

# Standard Indian registration plate patterns:
# - Regular state/district plates: e.g. OD02AB1234, MH12DE1433, DL3CAF1234, KA01A1234
# - Bharat (BH) series plates: e.g. 22BH1234AA
INDIAN_STANDARD_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
INDIAN_BH_PATTERN = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

# Conservative local auto-confirmation policy, not a registry lookup.
# Keep legacy prefixes for older vehicles. Other series go to a reviewer.
AUTO_CONFIRM_PREFIXES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP "
    "MZ NL OD OR PB PY RJ SK TN TR TS TG UA UK UP WB".split()
)

# Generic alphanumeric plate pattern (4 to 12 chars, at least 1 letter and 1 digit)
GENERIC_ALNUM_PATTERN = re.compile(r"^[A-Z0-9]{4,12}$")

# Characters frequently confused by OCR engines (preserved as review hints, never blindly replaced)
AMBIGUOUS_CHAR_GROUPS: Dict[str, str] = {
    "O": "O/0",
    "0": "O/0",
    "I": "I/1",
    "1": "I/1",
    "B": "B/8",
    "8": "B/8",
    "S": "S/5",
    "5": "S/5",
}


@dataclass(frozen=True)
class ValidationResult:
    """Structured result from registration format and confidence checks."""

    raw_text: str
    normalized_text: str
    is_alphanumeric_valid: bool
    is_format_valid: bool
    is_confident: bool
    needs_manual_review: bool
    review_reasons: List[str]
    ambiguous_characters: List[str]


def setup_logging(
    log_file: Path = config.LOG_FILE_PATH,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure application-wide logging with a rotating file handler and console output."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("vehicle_monitoring")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def get_logger(module_name: str) -> logging.Logger:
    """Return a child logger under the application namespace."""
    setup_logging()
    return logging.getLogger(f"vehicle_monitoring.{module_name}")


def current_timestamp_iso() -> str:
    """Return the current local timestamp in ISO 8601 format including timezone offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def normalize_plate_text(raw_text: Optional[str]) -> str:
    """
    Normalize candidate registration text:
    - Handle None safely
    - Convert to uppercase
    - Strip spaces, hyphens, dots, and non-alphanumeric noise
    """
    if not raw_text:
        return ""
    upper_text = raw_text.upper().strip()
    return re.sub(r"[^A-Z0-9]", "", upper_text)


def detect_ambiguous_characters(normalized_text: str) -> List[str]:
    """Identify characters in a normalized plate that belong to common OCR confusion pairs."""
    seen: List[str] = []
    for ch in normalized_text:
        group = AMBIGUOUS_CHAR_GROUPS.get(ch)
        if group and group not in seen:
            seen.append(group)
    return seen


def validate_plate_format(
    normalized_text: str,
    mode: str = "indian",
) -> tuple[bool, bool, Optional[str]]:
    """
    Validate normalized registration text separately from recognition correctness.

    Returns:
        (is_alphanumeric_valid, is_format_valid, reason_if_invalid)
    """
    if not normalized_text:
        return False, False, "Empty OCR text"

    if not GENERIC_ALNUM_PATTERN.match(normalized_text):
        return (
            False,
            False,
            f"Text '{normalized_text}' must be 4-12 alphanumeric characters",
        )

    has_letter = any(ch.isalpha() for ch in normalized_text)
    has_digit = any(ch.isdigit() for ch in normalized_text)
    if not (has_letter and has_digit):
        return (
            True,
            False,
            f"Text '{normalized_text}' should contain both letters and digits",
        )

    mode_clean = (mode or "indian").strip().lower()
    if mode_clean == "indian":
        if INDIAN_STANDARD_PATTERN.match(normalized_text) or INDIAN_BH_PATTERN.match(normalized_text):
            return True, True, None
        return (
            True,
            False,
            f"Text '{normalized_text}' does not match standard Indian registration pattern",
        )

    return True, True, None


def review_candidates(text: str, mode: str = "indian") -> list[str]:
    """Offer bounded, unverified alternatives only for a malformed standard plate."""
    value = normalize_plate_text(text)
    if (mode != "indian" or value[:2] not in AUTO_CONFIRM_PREFIXES
            or not 7 <= len(value) <= 11 or validate_plate_format(value)[1]):
        return []
    digits = str.maketrans("OIZSB", "01258")
    letters = str.maketrans("01258", "OIZSB")
    options = []
    for district_length in (2, 1):
        split = 2 + district_length
        if not 0 <= len(value) - split - 4 <= 3:
            continue
        candidate = (value[:2] + value[2:split].translate(digits)
                     + value[split:-4].translate(letters) + value[-4:].translate(digits))
        changes = sum(a != b for a, b in zip(candidate, value))
        if 1 <= changes <= 2 and INDIAN_STANDARD_PATTERN.fullmatch(candidate):
            options.append(candidate)
    return options


def evaluate_recognition(
    raw_text: Optional[str],
    detection_confidence: Optional[float],
    ocr_confidence: Optional[float],
    yolo_threshold: float = config.YOLO_CONFIDENCE,
    ocr_threshold: float = config.OCR_CONFIDENCE,
    validation_mode: str = config.PLATE_VALIDATION_MODE,
) -> ValidationResult:
    """
    Perform full validation & confidence checks on a plate recognition candidate.

    Note: Even when `is_format_valid` and `is_confident` are True, format validity
    never proves exact vehicle identity; human review remains available.
    """
    normalized = normalize_plate_text(raw_text)
    alnum_valid, format_valid, format_reason = validate_plate_format(normalized, mode=validation_mode)

    reasons: List[str] = []
    if not alnum_valid or not format_valid:
        if format_reason:
            reasons.append(format_reason)

    det_conf = 0.0 if detection_confidence is None else float(detection_confidence)
    ocr_val = 0.0 if ocr_confidence is None else float(ocr_confidence)

    if det_conf < yolo_threshold:
        reasons.append(f"Low YOLO confidence ({det_conf:.2f} < {yolo_threshold:.2f})")
    if ocr_val < ocr_threshold:
        reasons.append(f"Low OCR confidence ({ocr_val:.2f} < {ocr_threshold:.2f})")

    is_confident = (det_conf >= yolo_threshold) and (ocr_val >= ocr_threshold)
    if (validation_mode.strip().lower() == "indian"
            and INDIAN_STANDARD_PATTERN.fullmatch(normalized)
            and normalized[:2] not in AUTO_CONFIRM_PREFIXES):
        reasons.append("Registration prefix outside the Indian auto-confirmation list")
    if any(ch.isalnum() and not ch.isascii() for ch in (raw_text or "")):
        reasons.append("Normalization removed a non-ASCII registration character")
    needs_manual_review = bool(reasons) or not (alnum_valid and format_valid and is_confident)
    ambiguous = detect_ambiguous_characters(normalized)

    return ValidationResult(
        raw_text=raw_text or "",
        normalized_text=normalized,
        is_alphanumeric_valid=alnum_valid,
        is_format_valid=format_valid,
        is_confident=is_confident,
        needs_manual_review=needs_manual_review,
        review_reasons=reasons,
        ambiguous_characters=ambiguous,
    )


def validate_input_extension(file_path: Path, kind: str) -> bool:
    """Check whether a file path has an allowed extension for 'image' or 'video'."""
    suffix = file_path.suffix.lower()
    if kind == "image":
        return suffix in config.SUPPORTED_IMAGE_EXTENSIONS
    if kind == "video":
        return suffix in config.SUPPORTED_VIDEO_EXTENSIONS
    return False


def get_process_memory_mb() -> Optional[float]:
    """Return current process Resident Set Size (RSS) in MB, or None if unavailable."""
    try:
        import psutil

        rss_bytes = psutil.Process().memory_info().rss
        return round(rss_bytes / (1024.0 * 1024.0), 1)
    except Exception:
        return None


def cleanup_old_evidence(evidence_dir: Path, retention_days: int) -> int:
    """
    Delete locally stored plate crop images older than `retention_days`.
    Returns the number of deleted files. A retention_days <= 0 disables deletion.
    """
    if retention_days <= 0 or not evidence_dir.is_dir():
        return 0
    cutoff = datetime.now().astimezone() - timedelta(days=retention_days)
    deleted = 0
    for item in evidence_dir.iterdir():
        if item.is_symlink() or not item.is_file() or not re.fullmatch(
                r"\d{8}_\d{6}_\d{6}_[\w-]+_[A-Z0-9]+\.jpg", item.name):
            continue
        try:
            mtime = datetime.fromtimestamp(item.stat().st_mtime).astimezone()
            if mtime < cutoff:
                item.unlink()
                deleted += 1
        except OSError:
            continue
    return deleted
