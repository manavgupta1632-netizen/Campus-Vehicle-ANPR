"""Automated UI smoke tests verifying all 6 Streamlit dashboard pages render without error."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import config
import database

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

PAGES = [
    "Overview Dashboard",
    "Live / Video Monitor",
    "Vehicle Search",
    "Vehicle Event History",
    "Manual Review Queue",
    "System Settings",
]


def test_all_dashboard_pages_render_without_exception(tmp_path: Path, monkeypatch) -> None:
    temp_db = tmp_path / "ui_test.db"
    monkeypatch.setattr(config, "DATABASE_PATH", temp_db)
    database.initialize_database(temp_db)
    database.save_vehicle_event(
        plate_number="OD02AB1234",
        event_type="ENTRY",
        camera_id="ENTRY_GATE_1",
        detection_confidence=0.88,
        ocr_confidence=0.91,
        review_status="confirmed",
        raw_ocr_text="OD 02 AB 1234",
        db_path=temp_db,
    )
    database.save_vehicle_event(
        plate_number="OD02AB12",
        event_type="EXIT",
        camera_id="EXIT_GATE_1",
        detection_confidence=0.72,
        ocr_confidence=0.45,
        review_status="pending",
        raw_ocr_text="OD02 AB 12",
        db_path=temp_db,
    )

    at = AppTest.from_file(str(APP_PATH), default_timeout=20).run()
    assert not at.exception, f"Initial page raised exception: {at.exception}"

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"
