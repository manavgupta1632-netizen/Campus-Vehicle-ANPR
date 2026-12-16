"""
Central configuration management for the Smart University Vehicle Monitoring System.

All file paths use pathlib.Path relative to the project root. Runtime overrides can be
supplied via environment variables, an optional .env file, or the safe JSON runtime
settings file managed by the dashboard.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple

BASE_DIR: Path = Path(__file__).resolve().parent


def _load_dotenv(dotenv_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not dotenv_path.is_file():
        return
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


_load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw: str) -> Path:
    """Resolve a relative or absolute path string against BASE_DIR."""
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# Core default paths
DATABASE_PATH: Path = _resolve_path(os.environ.get("DATABASE_PATH", "database/vehicle_records.db"))
MODEL_PATH: Path = _resolve_path(os.environ.get("MODEL_PATH", "models/license_plate_detector.pt"))
EVIDENCE_DIRECTORY: Path = _resolve_path(os.environ.get("EVIDENCE_DIRECTORY", "detected_plates"))
LOG_DIRECTORY: Path = _resolve_path(os.environ.get("LOG_DIRECTORY", "logs"))
LOG_FILE_PATH: Path = LOG_DIRECTORY / "application.log"
DATA_DIRECTORY: Path = BASE_DIR / "data"
SAMPLE_VIDEOS_DIRECTORY: Path = DATA_DIRECTORY / "sample_videos"
TEST_IMAGES_DIRECTORY: Path = DATA_DIRECTORY / "test_images"
PROCESSED_DATA_DIRECTORY: Path = DATA_DIRECTORY / "processed"
RUNTIME_SETTINGS_PATH: Path = BASE_DIR / "database" / "runtime_settings.json"

# Default thresholds and processing parameters
YOLO_CONFIDENCE: float = _env_float("YOLO_CONFIDENCE", 0.40)
OCR_CONFIDENCE: float = _env_float("OCR_CONFIDENCE", 0.60)
DUPLICATE_COOLDOWN_SECONDS: int = _env_int("DUPLICATE_COOLDOWN_SECONDS", 60)
FRAME_SKIP: int = max(1, _env_int("FRAME_SKIP", 3))
DISPLAY_UPDATE_INTERVAL: int = max(1, _env_int("DISPLAY_UPDATE_INTERVAL", 5))
MAX_UPLOAD_MB: int = max(1, _env_int("MAX_UPLOAD_MB", 200))
YOLO_IMAGE_SIZE: int = max(160, _env_int("YOLO_IMAGE_SIZE", 640))

# Source / Camera configuration
DEFAULT_CAMERA_ID: str = os.environ.get("DEFAULT_CAMERA_ID", "ENTRY_GATE_1")
DEFAULT_EVENT_TYPE: str = os.environ.get("DEFAULT_EVENT_TYPE", "ENTRY").upper()
DEFAULT_CAMERA_ROLES: Dict[str, str] = {
    "ENTRY_GATE_1": "ENTRY",
    "EXIT_GATE_1": "EXIT",
}

# Evidence & validation defaults
SAVE_EVIDENCE_IMAGES: bool = _env_bool("SAVE_EVIDENCE_IMAGES", True)
EVIDENCE_RETENTION_DAYS: int = max(0, _env_int("EVIDENCE_RETENTION_DAYS", 30))
PLATE_VALIDATION_MODE: str = os.environ.get("PLATE_VALIDATION_MODE", "indian").lower()
ENABLE_IP_CAMERA: bool = _env_bool("ENABLE_IP_CAMERA", False)

# Supported input formats
SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4",)

# Valid database / domain enums
VALID_EVENT_TYPES: Tuple[str, ...] = ("ENTRY", "EXIT")
VALID_REVIEW_STATUSES: Tuple[str, ...] = ("pending", "confirmed", "rejected")


@dataclass
class PreprocessingConfig:
    """Configuration options for cropped license-plate preprocessing."""

    convert_grayscale: bool = True
    resize_enabled: bool = True
    min_width_px: int = 240
    scale_factor: float = 2.0
    apply_clahe: bool = True
    apply_threshold: bool = False
    denoise: bool = True


@dataclass
class RuntimeSettings:
    """Mutable runtime settings persisted safely in JSON for dashboard configuration."""

    model_path: str = str(MODEL_PATH.relative_to(BASE_DIR)) if MODEL_PATH.is_relative_to(BASE_DIR) else str(MODEL_PATH)
    yolo_confidence: float = YOLO_CONFIDENCE
    ocr_confidence: float = OCR_CONFIDENCE
    duplicate_cooldown_seconds: int = DUPLICATE_COOLDOWN_SECONDS
    frame_skip: int = FRAME_SKIP
    display_update_interval: int = DISPLAY_UPDATE_INTERVAL
    max_upload_mb: int = MAX_UPLOAD_MB
    yolo_image_size: int = YOLO_IMAGE_SIZE
    save_evidence_images: bool = SAVE_EVIDENCE_IMAGES
    evidence_retention_days: int = EVIDENCE_RETENTION_DAYS
    plate_validation_mode: str = PLATE_VALIDATION_MODE
    camera_roles: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CAMERA_ROLES))
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)

    def resolved_model_path(self) -> Path:
        """Return an absolute Path for the configured model_path."""
        return _resolve_path(self.model_path)


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist."""
    for directory in (
        DATABASE_PATH.parent,
        MODEL_PATH.parent,
        EVIDENCE_DIRECTORY,
        LOG_DIRECTORY,
        SAMPLE_VIDEOS_DIRECTORY,
        TEST_IMAGES_DIRECTORY,
        PROCESSED_DATA_DIRECTORY,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def load_runtime_settings(settings_path: Path = RUNTIME_SETTINGS_PATH) -> RuntimeSettings:
    """Load runtime settings from JSON, falling back to config defaults safely."""
    defaults = RuntimeSettings()
    if not settings_path.is_file():
        return defaults
    try:
        raw: Dict[str, Any] = json.loads(settings_path.read_text(encoding="utf-8"))
        prep_raw = raw.get("preprocessing", {})
        preprocessing = PreprocessingConfig(
            convert_grayscale=bool(prep_raw.get("convert_grayscale", defaults.preprocessing.convert_grayscale)),
            resize_enabled=bool(prep_raw.get("resize_enabled", defaults.preprocessing.resize_enabled)),
            min_width_px=max(60, int(prep_raw.get("min_width_px", defaults.preprocessing.min_width_px))),
            scale_factor=max(1.0, float(prep_raw.get("scale_factor", defaults.preprocessing.scale_factor))),
            apply_clahe=bool(prep_raw.get("apply_clahe", defaults.preprocessing.apply_clahe)),
            apply_threshold=bool(prep_raw.get("apply_threshold", defaults.preprocessing.apply_threshold)),
            denoise=bool(prep_raw.get("denoise", defaults.preprocessing.denoise)),
        )
        roles_raw = raw.get("camera_roles", defaults.camera_roles)
        camera_roles = {
            str(k).strip(): str(v).strip().upper()
            for k, v in roles_raw.items()
            if str(k).strip() and str(v).strip().upper() in VALID_EVENT_TYPES
        }
        if not camera_roles:
            camera_roles = dict(DEFAULT_CAMERA_ROLES)

        mode = str(raw.get("plate_validation_mode", defaults.plate_validation_mode)).lower()
        if mode not in {"indian", "generic"}:
            mode = "indian"

        return RuntimeSettings(
            model_path=str(raw.get("model_path", defaults.model_path)),
            yolo_confidence=min(1.0, max(0.05, float(raw.get("yolo_confidence", defaults.yolo_confidence)))),
            ocr_confidence=min(1.0, max(0.05, float(raw.get("ocr_confidence", defaults.ocr_confidence)))),
            duplicate_cooldown_seconds=max(
                0, int(raw.get("duplicate_cooldown_seconds", defaults.duplicate_cooldown_seconds))
            ),
            frame_skip=max(1, int(raw.get("frame_skip", defaults.frame_skip))),
            display_update_interval=max(
                1, int(raw.get("display_update_interval", defaults.display_update_interval))
            ),
            max_upload_mb=max(1, int(raw.get("max_upload_mb", defaults.max_upload_mb))),
            yolo_image_size=max(160, int(raw.get("yolo_image_size", defaults.yolo_image_size))),
            save_evidence_images=bool(raw.get("save_evidence_images", defaults.save_evidence_images)),
            evidence_retention_days=max(0, int(raw.get("evidence_retention_days", defaults.evidence_retention_days))),
            plate_validation_mode=mode,
            camera_roles=camera_roles,
            preprocessing=preprocessing,
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return defaults


def save_runtime_settings(settings: RuntimeSettings, settings_path: Path = RUNTIME_SETTINGS_PATH) -> None:
    """Persist runtime settings safely to JSON."""
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(settings)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile("w", encoding="utf-8", dir=settings_path.parent, delete=False) as out:
        temp = Path(out.name)
        json.dump(payload, out, indent=2)
    try:
        temp.replace(settings_path)
    finally:
        temp.unlink(missing_ok=True)
