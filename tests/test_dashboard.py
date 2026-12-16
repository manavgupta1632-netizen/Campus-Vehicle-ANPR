"""Automated UI smoke tests verifying all 8 Streamlit dashboard pages render without error."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import access
import config
import pytest
import database

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

PAGES = [
    "Overview Dashboard",
    "Live / Video Monitor",
    "Campus Analytics",
    "Vehicle Search",
    "Vehicle Event History",
    "Manual Review Queue",
    "System Settings",
    "Administration",
]


@pytest.fixture(autouse=True)
def isolated_accounts(monkeypatch, tmp_path):
    monkeypatch.setattr(access, "STORE", tmp_path / "accounts.db")
    monkeypatch.setattr(config, "EVIDENCE_DIRECTORY", tmp_path / "evidence")
    access.create_user("tester", "temporary fixture passphrase")


def signed_in(name="tester"):
    at = AppTest.from_file(str(APP_PATH), default_timeout=45).run()
    at.text_input[0].set_value(name)
    at.text_input[1].set_value("temporary fixture passphrase")
    at.button[0].click().run()
    return at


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

    at = signed_in()
    assert not at.exception, f"Initial page raised exception: {at.exception}"

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"
        if page_name == "Administration":
            assert {"Create operator", "Create verified backup"} <= {b.label for b in at.button}


def test_empty_overview_actions_and_recording_time(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "empty.db")
    at = signed_in()
    next(b for b in at.button if b.label == "Open monitor").click().run()
    at.selectbox[0].set_value("Upload Video").run()
    at.toggle[0].set_value(True).run()
    assert at.selectbox[2].disabled
    assert any(s.label == "Line from top (%)" for s in at.slider)
    at.checkbox(key="review_only").check().run()
    next(c for c in at.checkbox if c.label == "Use recording start time").check().run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Overview Dashboard").run()
    next(b for b in at.button if b.label == "Review readings").click().run()
    assert at.sidebar.radio[0].value == "Manual Review Queue"
    assert not at.exception


def test_weekly_analytics_navigation(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "weekly.db")
    at = signed_in()
    next(b for b in at.button if b.label == "Explore campus analytics").click().run()
    next(r for r in at.radio if r.label == "Report period").set_value("Weekly").run()
    assert not at.exception
    assert len(at.dataframe[-1].value) == 7
    assert at.get("download_button")[0].label == "Download weekly report"


def test_operator_review_and_logout(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "operator.db")
    admin = access.authenticate("tester", "temporary fixture passphrase")
    access.create_user("reviewer", "temporary fixture passphrase", admin=admin)
    database.initialize_database()
    eid = database.save_vehicle_event("OD02AB1234", "ENTRY", "ENTRY_GATE_1", .8, .9)
    at = signed_in("reviewer")
    assert "Administration" not in at.sidebar.radio[0].options
    assert "System Settings" not in at.sidebar.radio[0].options
    at.sidebar.radio[0].set_value("Vehicle Event History").run()
    assert not at.get("download_button")
    at.sidebar.radio[0].set_value("Manual Review Queue").run()
    at.button(key=f"confirm_{eid}").click().run()
    assert "reviewer" in database.get_audit_history(event_id=eid)[0]["reviewer_note"]
    next(b for b in at.sidebar.button if b.label == "Sign out").click().run()
    assert not at.sidebar.radio and not at.exception


def test_image_based_hint_takes_priority(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "hints.db")
    database.initialize_database()
    note = "Unverified district re-read: DL3CAF1234"
    database.save_vehicle_event("DLSCAF1234", "ENTRY", "ENTRY_GATE_1", .9, .9,
                                review_status="pending", review_notes=note)
    at = signed_in()
    at.sidebar.radio[0].set_value("Manual Review Queue").run()
    assert not at.exception
    assert any(note in c.value for c in at.caption)
    assert not any(e.label == "Possible character mix-ups" for e in at.expander)
    assert at.text_input[0].value == "DLSCAF1234"
