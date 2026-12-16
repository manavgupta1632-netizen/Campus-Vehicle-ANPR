"""
Entry/Exit event processing and duplicate suppression module.

Determines ENTRY vs EXIT from the configured camera/source role, validates OCR text
and confidence thresholds, suppresses repeated observations within a cooldown window,
and routes uncertain readings to the manual review queue in SQLite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import config
import database
from utils import ValidationResult, current_timestamp_iso, evaluate_recognition, get_logger

logger = get_logger("event_processor")


@dataclass
class EventDecision:
    """Outcome of processing a single plate observation."""

    action: str  # "saved", "suppressed_duplicate", "ignored_empty", "error"
    event_id: Optional[int]
    plate_number: str
    raw_text: str
    event_type: str
    camera_id: str
    review_status: str
    validation: ValidationResult
    reason: str
    evidence_path: Optional[str] = None


@dataclass
class EventProcessor:
    """
    Stateful event processor handling gate role mapping, cooldown-based duplicate
    suppression, optional multi-observation confirmation, and SQLite persistence.
    """

    camera_roles: Dict[str, str] = field(default_factory=lambda: dict(config.DEFAULT_CAMERA_ROLES))
    yolo_confidence: float = config.YOLO_CONFIDENCE
    ocr_confidence: float = config.OCR_CONFIDENCE
    duplicate_cooldown_seconds: int = config.DUPLICATE_COOLDOWN_SECONDS
    validation_mode: str = config.PLATE_VALIDATION_MODE
    db_path: Optional[Path] = None
    require_manual_review_for_all: bool = False
    _recent_events: Dict[Tuple[str, str, str], datetime] = field(default_factory=dict, init=False)

    def resolve_event_type(self, camera_id: str, fallback_event_type: Optional[str] = None) -> str:
        """
        Determine ENTRY or EXIT strictly from the configured camera/source role.
        Never assumes a single camera inherently knows vehicle direction.
        """
        cam_key = (camera_id or "").strip()
        if cam_key in self.camera_roles:
            role = self.camera_roles[cam_key].strip().upper()
            if role in config.VALID_EVENT_TYPES:
                return role

        if fallback_event_type and fallback_event_type.strip().upper() in config.VALID_EVENT_TYPES:
            return fallback_event_type.strip().upper()

        raise ValueError(
            f"Camera source '{camera_id}' has no configured ENTRY/EXIT role. "
            f"Configured sources: {list(self.camera_roles.keys())}"
        )

    def _parse_iso(self, ts_str: str) -> Optional[datetime]:
        try:
            dt = datetime.fromisoformat(ts_str)
            if dt.tzinfo is None:
                return dt.replace(tzinfo=datetime.now().astimezone().tzinfo)
            return dt
        except ValueError:
            return None

    def is_duplicate_observation(
        self,
        plate_number: str,
        event_type: str,
        camera_id: str,
        observation_time: Optional[datetime] = None,
    ) -> bool:
        """
        Check whether the same plate was already recorded for the same event type/source
        within `duplicate_cooldown_seconds`. Checks both the in-memory cache and SQLite.
        """
        if self.duplicate_cooldown_seconds <= 0:
            return False

        now_dt = (observation_time or datetime.now()).astimezone()
        cooldown = timedelta(seconds=self.duplicate_cooldown_seconds)
        cache_key = (plate_number, event_type, camera_id)

        last_seen = self._recent_events.get(cache_key)
        if last_seen is not None and timedelta(0) <= now_dt - last_seen < cooldown:
            return True

        # Check database for recent matching event (protects across app restarts/video replays)
        previous = database.last_matching_time(
            plate_number, event_type, camera_id, now_dt.isoformat(), self.db_path
        )
        row_dt = self._parse_iso(previous) if previous else None
        if row_dt is not None and timedelta(0) <= now_dt - row_dt < cooldown:
            self._recent_events[cache_key] = row_dt
            return True

        return False

    def reset_cooldown_cache(self) -> None:
        """Clear in-memory duplicate tracking cache."""
        self._recent_events.clear()

    def process_observation(
        self,
        raw_text: Optional[str],
        detection_confidence: float,
        ocr_confidence: float,
        camera_id: str,
        evidence_path: Optional[str] = None,
        fallback_event_type: Optional[str] = None,
        observation_time: Optional[datetime] = None,
        vehicle_type: Optional[str] = None,
        evidence_factory: Optional[Callable[[], str]] = None,
        review_reason: str = "",
        source_note: str = "",
        preview: bool = False,
        crossing_role: Optional[str] = None,
    ) -> EventDecision:
        """
        Validate a plate reading, determine its gate role, check duplicate cooldown,
        and persist the resulting confirmed or pending event into SQLite.
        """
        if crossing_role is not None and crossing_role not in config.VALID_EVENT_TYPES:
            raise ValueError("Unknown crossing direction")
        event_type = crossing_role or self.resolve_event_type(camera_id, fallback_event_type=fallback_event_type)
        obs_dt = (observation_time or datetime.now()).astimezone()
        obs_iso = obs_dt.isoformat(timespec="seconds")

        validation = evaluate_recognition(
            raw_text=raw_text,
            detection_confidence=detection_confidence,
            ocr_confidence=ocr_confidence,
            yolo_threshold=self.yolo_confidence,
            ocr_threshold=self.ocr_confidence,
            validation_mode=self.validation_mode,
        )

        storage_plate = validation.normalized_text if validation.normalized_text else "UNREADABLE"

        if preview:
            return EventDecision("tracking", None, storage_plate, validation.raw_text,
                                 event_type, camera_id, "pending", validation,
                                 "Tracking plate across frames")

        # If OCR produced no characters and YOLO detection itself is below threshold, ignore noise
        if not validation.normalized_text and detection_confidence < self.yolo_confidence:
            return EventDecision(
                action="ignored_empty",
                event_id=None,
                plate_number=storage_plate,
                raw_text=validation.raw_text,
                event_type=event_type,
                camera_id=camera_id,
                review_status="rejected",
                validation=validation,
                reason="Empty OCR text and below-threshold YOLO detection ignored.",
                evidence_path=evidence_path,
            )

        # Suppress repeated observations of the same plate within the cooldown window
        if storage_plate != "UNREADABLE" and self.is_duplicate_observation(
            plate_number=storage_plate,
            event_type=event_type,
            camera_id=camera_id,
            observation_time=obs_dt,
        ):
            logger.info(
                "Suppressed duplicate %s event for plate=%s at camera=%s (cooldown=%ds)",
                event_type,
                storage_plate,
                camera_id,
                self.duplicate_cooldown_seconds,
            )
            return EventDecision(
                action="suppressed_duplicate",
                event_id=None,
                plate_number=storage_plate,
                raw_text=validation.raw_text,
                event_type=event_type,
                camera_id=camera_id,
                review_status="pending" if validation.needs_manual_review else "confirmed",
                validation=validation,
                reason=f"Duplicate {event_type} suppressed within {self.duplicate_cooldown_seconds}s cooldown.",
                evidence_path=evidence_path,
            )

        needs_review = bool(review_reason) or validation.needs_manual_review or self.require_manual_review_for_all
        review_status = "pending" if needs_review else "confirmed"

        notes_parts: List[str] = list(validation.review_reasons)
        if self.require_manual_review_for_all:
            notes_parts.append("Operator requested review of every reading")
        notes_parts.extend(note for note in (review_reason, source_note) if note)
        if validation.ambiguous_characters:
            notes_parts.append(
                "Ambiguous chars present: " + ", ".join(validation.ambiguous_characters)
            )
        review_notes = "; ".join(notes_parts) if notes_parts else "Passed automated confidence and format checks."

        if evidence_factory is not None:
            evidence_path = evidence_factory()
        event_id = database.save_vehicle_event(
            plate_number=storage_plate,
            event_type=event_type,
            camera_id=camera_id,
            detection_confidence=round(float(detection_confidence), 4),
            ocr_confidence=round(float(ocr_confidence), 4),
            review_status=review_status,
            evidence_path=evidence_path,
            event_time=obs_iso,
            raw_ocr_text=validation.raw_text,
            review_notes=review_notes,
            vehicle_type=vehicle_type,
            db_path=self.db_path,
        )

        self._recent_events[(storage_plate, event_type, camera_id)] = obs_dt

        reason_msg = (
            f"Saved {event_type} event #{event_id} as '{review_status}'"
            + (f" ({'; '.join(validation.review_reasons)})" if validation.review_reasons else "")
        )
        return EventDecision(
            action="saved",
            event_id=event_id,
            plate_number=storage_plate,
            raw_text=validation.raw_text,
            event_type=event_type,
            camera_id=camera_id,
            review_status=review_status,
            validation=validation,
            reason=reason_msg,
            evidence_path=evidence_path,
        )


def build_event_processor(settings: Optional[config.RuntimeSettings] = None, db_path: Optional[Path] = None) -> EventProcessor:
    """Create an EventProcessor initialized from RuntimeSettings."""
    cfg = settings or config.load_runtime_settings()
    return EventProcessor(
        camera_roles=dict(cfg.camera_roles),
        yolo_confidence=cfg.yolo_confidence,
        ocr_confidence=cfg.ocr_confidence,
        duplicate_cooldown_seconds=cfg.duplicate_cooldown_seconds,
        validation_mode=cfg.plate_validation_mode,
        db_path=db_path,
    )
