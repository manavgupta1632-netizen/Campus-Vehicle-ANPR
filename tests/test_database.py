"""Automated tests for SQLite database operations in database.py."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import database


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_vehicle_records.db"
    database.initialize_database(db_file)
    return db_file


def test_initialize_database_creates_tables(temp_db: Path) -> None:
    conn = sqlite3.connect(str(temp_db))
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
    }
    conn.close()
    assert "vehicles" in tables
    assert "vehicle_events" in tables
    assert "review_audit_log" in tables


def test_add_vehicle_handles_duplicates_safely(temp_db: Path) -> None:
    first = database.add_vehicle("od02 ab 1234", vehicle_type="Car", db_path=temp_db)
    second = database.add_vehicle("OD02AB1234", vehicle_type="SUV", db_path=temp_db)
    assert first is True
    assert second is False


def test_save_and_retrieve_vehicle_events(temp_db: Path) -> None:
    event_id = database.save_vehicle_event(
        plate_number="OD02AB1234",
        event_type="ENTRY",
        camera_id="ENTRY_GATE_1",
        detection_confidence=0.89,
        ocr_confidence=0.92,
        review_status="confirmed",
        raw_ocr_text="OD 02 AB 1234",
        event_time="2026-12-10T09:15:00+05:30",
        db_path=temp_db,
    )
    assert event_id > 0

    events = database.get_all_events(db_path=temp_db)
    assert len(events) == 1
    assert events[0]["plate_number"] == "OD02AB1234"
    assert events[0]["event_type"] == "ENTRY"
    assert events[0]["review_status"] == "confirmed"


def test_search_vehicle_and_history(temp_db: Path) -> None:
    assert database.search_vehicle("MH12DE1433", db_path=temp_db) is None

    database.save_vehicle_event(
        plate_number="MH12DE1433",
        event_type="ENTRY",
        camera_id="ENTRY_GATE_1",
        detection_confidence=0.88,
        ocr_confidence=0.91,
        review_status="confirmed",
        event_time="2026-12-10T08:00:00+05:30",
        db_path=temp_db,
    )
    result = database.search_vehicle("mh12-de-1433", db_path=temp_db)
    assert result is not None
    assert result["plate_number"] == "MH12DE1433"
    assert result["total_events"] == 1
    assert "Unresolved" in result["campus_status"]

    history = database.get_vehicle_history("MH12DE1433", db_path=temp_db)
    assert len(history) == 1


def test_update_review_status_and_correct_plate_with_audit(temp_db: Path) -> None:
    eid = database.save_vehicle_event(
        plate_number="OD02AB123B",
        event_type="EXIT",
        camera_id="EXIT_GATE_1",
        detection_confidence=0.75,
        ocr_confidence=0.45,
        review_status="pending",
        raw_ocr_text="OD02 AB 123B",
        db_path=temp_db,
    )
    pending = database.get_pending_reviews(db_path=temp_db)
    assert len(pending) == 1

    assert database.update_corrected_plate(eid, "OD02AB1238", new_status="confirmed", db_path=temp_db) is True
    assert database.get_pending_reviews(db_path=temp_db) == []

    updated = database.get_vehicle_history("OD02AB1238", db_path=temp_db)
    assert len(updated) == 1
    assert updated[0]["review_status"] == "confirmed"

    audits = database.get_audit_history(event_id=eid, db_path=temp_db)
    assert len(audits) == 1
    assert audits[0]["previous_plate"] == "OD02AB123B"
    assert audits[0]["new_plate"] == "OD02AB1238"


def test_statistics_export_and_delete(temp_db: Path, tmp_path: Path) -> None:
    e1 = database.save_vehicle_event(
        plate_number="KA01MJ2024",
        event_type="ENTRY",
        camera_id="ENTRY_GATE_1",
        detection_confidence=0.90,
        ocr_confidence=0.90,
        review_status="confirmed",
        event_time="2026-12-10T10:00:00+05:30",
        db_path=temp_db,
    )
    database.save_vehicle_event(
        plate_number="KA01MJ2024",
        event_type="EXIT",
        camera_id="EXIT_GATE_1",
        detection_confidence=0.92,
        ocr_confidence=0.88,
        review_status="confirmed",
        event_time="2026-12-10T12:00:00+05:30",
        db_path=temp_db,
    )
    stats = database.get_event_statistics(db_path=temp_db)
    assert stats["total_events"] == 2
    assert stats["total_entries"] == 1
    assert stats["total_exits"] == 1
    assert stats["unique_plates"] == 1
    assert stats["unresolved_entries"] == 0

    csv_path = tmp_path / "export.csv"
    csv_text = database.export_events(output_path=csv_path, db_path=temp_db)
    assert "KA01MJ2024" in csv_text
    assert csv_path.is_file()

    assert database.delete_event(e1, db_path=temp_db) is True
    assert len(database.get_all_events(db_path=temp_db)) == 1


def test_pending_exit_does_not_clear_confirmed_entry(temp_db):
    for role, status in [("ENTRY", "confirmed"), ("EXIT", "pending")]:
        eid = database.save_vehicle_event(plate_number="OD02AB1234", event_type=role,
            camera_id=role, detection_confidence=.9, ocr_confidence=.8, review_status=status,
            review_notes="Video frame 25", db_path=temp_db)
    stats = database.get_event_statistics(temp_db)
    assert stats["total_exits"] == 0
    assert stats["unresolved_entries"] == 1
    assert stats["daily_counts"][0]["exits"] == 0
    database.update_review_status(eid, "confirmed", reviewer_note="Checked", db_path=temp_db)
    assert database.get_event_statistics(temp_db)["unresolved_entries"] == 0
    assert "Video frame 25" in database.get_all_events(db_path=temp_db)[0]["review_notes"]
