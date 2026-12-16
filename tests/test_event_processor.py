"""Automated tests for entry/exit event logic and duplicate suppression."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

import database
from event_processor import EventProcessor


@pytest.fixture()
def processor(tmp_path: Path) -> EventProcessor:
    db_path = tmp_path / "events.db"
    database.initialize_database(db_path)
    return EventProcessor(
        camera_roles={"ENTRY_GATE_1": "ENTRY", "EXIT_GATE_1": "EXIT"},
        yolo_confidence=0.40,
        ocr_confidence=0.60,
        duplicate_cooldown_seconds=60,
        validation_mode="indian",
        db_path=db_path,
    )


def test_entry_and_exit_events(processor: EventProcessor) -> None:
    t0 = datetime(2026, 12, 10, 9, 0, 0).astimezone()
    entry_decision = processor.process_observation(
        raw_text="OD02AB1234",
        detection_confidence=0.88,
        ocr_confidence=0.91,
        camera_id="ENTRY_GATE_1",
        observation_time=t0,
    )
    assert entry_decision.action == "saved"
    assert entry_decision.event_type == "ENTRY"
    assert entry_decision.review_status == "confirmed"

    exit_decision = processor.process_observation(
        raw_text="OD02AB1234",
        detection_confidence=0.86,
        ocr_confidence=0.89,
        camera_id="EXIT_GATE_1",
        observation_time=t0 + timedelta(minutes=15),
    )
    assert exit_decision.action == "saved"
    assert exit_decision.event_type == "EXIT"
    assert exit_decision.review_status == "confirmed"


def test_duplicate_suppression_within_cooldown_and_after_expiry(processor: EventProcessor) -> None:
    t0 = datetime(2026, 12, 10, 10, 0, 0).astimezone()
    first = processor.process_observation(
        raw_text="MH12DE1433",
        detection_confidence=0.90,
        ocr_confidence=0.92,
        camera_id="ENTRY_GATE_1",
        observation_time=t0,
    )
    assert first.action == "saved"

    repeated = processor.process_observation(
        raw_text="MH12DE1433",
        detection_confidence=0.91,
        ocr_confidence=0.93,
        camera_id="ENTRY_GATE_1",
        observation_time=t0 + timedelta(seconds=10),
    )
    assert repeated.action == "suppressed_duplicate"

    # Different vehicle is NOT suppressed
    other = processor.process_observation(
        raw_text="DL3CAF4321",
        detection_confidence=0.85,
        ocr_confidence=0.87,
        camera_id="ENTRY_GATE_1",
        observation_time=t0 + timedelta(seconds=12),
    )
    assert other.action == "saved"

    # Same vehicle after cooldown expiry IS saved again
    after_cooldown = processor.process_observation(
        raw_text="MH12DE1433",
        detection_confidence=0.90,
        ocr_confidence=0.90,
        camera_id="ENTRY_GATE_1",
        observation_time=t0 + timedelta(seconds=90),
    )
    assert after_cooldown.action == "saved"


def test_uncertain_ocr_routed_to_manual_review(processor: EventProcessor) -> None:
    decision = processor.process_observation(
        raw_text="OD02??12",
        detection_confidence=0.78,
        ocr_confidence=0.42,
        camera_id="ENTRY_GATE_1",
    )
    assert decision.action == "saved"
    assert decision.review_status == "pending"

    pending = database.get_pending_reviews(db_path=processor.db_path)
    assert len(pending) == 1


def test_unconfigured_camera_raises_value_error(processor: EventProcessor) -> None:
    with pytest.raises(ValueError):
        processor.process_observation(
            raw_text="OD02AB1234",
            detection_confidence=0.90,
            ocr_confidence=0.90,
            camera_id="UNKNOWN_CAM",
        )


def test_duplicate_does_not_write_evidence(processor):
    calls = []
    for _ in range(2):
        processor.process_observation("OD02AB1234", .93, .94, "ENTRY_GATE_1",
                                      evidence_factory=lambda: calls.append(1) or "plate.jpg")
    assert calls == [1]


def test_replaying_older_footage_ignores_future_matches(processor):
    start = datetime(2025, 1, 1, 8).astimezone()

    def read(minutes):
        return processor.process_observation("OD02AB1234", .95, .96, "ENTRY_GATE_1",
            observation_time=start + timedelta(minutes=minutes)).action

    for minute in range(10, 22, 2):
        assert read(minute) == "saved"
    assert read(0) == "saved"
    processor.reset_cooldown_cache()
    assert read(0) == "suppressed_duplicate"


def test_review_only_blocks_high_confidence_confirmation(processor):
    processor.require_manual_review_for_all = True
    decision = processor.process_observation("OD02AB1234", .99, .99, "ENTRY_GATE_1")
    assert decision.review_status == "pending"
    assert "Operator requested" in database.get_pending_reviews(processor.db_path)[0]["review_notes"]
