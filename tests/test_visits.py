from datetime import datetime

from visits import build_report


def event(number, day, role="ENTRY", plate="OD02AB1234", status="confirmed", hour=10):
    return dict(event_id=number, plate_number=plate, event_type=role, camera_id="GATE",
                event_time=datetime(2026, 1, day, hour).astimezone().isoformat(), review_status=status)


def test_midnight_and_cutoff():
    rows = [event(1, 1, hour=23), event(2, 2, "EXIT", hour=1)]
    before = build_report(rows, datetime(2026, 1, 2, 0, 30))
    assert before["active"][0]["Overnight"]
    assert before["active"][0]["Elapsed"] == "1:30:00"
    after = build_report(rows[::-1], datetime(2026, 1, 2, 2))
    assert after["mean_minutes"] == 120
    assert after["daily"][0]["Overnight"] == 1
    assert not after["active"]


def test_pairing_gaps_and_review_states():
    rows = [event(1, 1, "EXIT"), event(2, 2), event(3, 3),
            event(4, 4, "EXIT", status="pending"), event(5, 5, "EXIT", status="rejected"),
            event(6, 6, plate="UNREADABLE")]
    report = build_report(rows, datetime(2026, 1, 7), 7)
    assert len(report["daily"]) == 7
    assert [r["Event"] for r in report["issues"]] == [3, 1]
    assert report["active"][0]["Elapsed"] == "3 days, 14:00:00"
    assert report["peaks"] == ["10:00"] and report["peak_count"] == 3
    assert report["mean_minutes"] is None


def test_tied_peaks_and_multiple_plates():
    report = build_report([event(1, 2), event(2, 2, plate="MH12AB1234", hour=11)],
                          datetime(2026, 1, 2, 12))
    assert report["peaks"] == ["10:00", "11:00"]
    assert len(report["active"]) == 2


def test_empty_week():
    report = build_report([], datetime(2026, 1, 3), 7)
    assert report["daily"][0]["Date"] == "2025-12-28"
    assert not report["peaks"]


def test_weekly_export_excludes_identifiers():
    from visits import export_summary

    report = build_report([event(1, 2), event(2, 2, "EXIT", hour=12)], datetime(2026, 1, 4), 7)
    output = export_summary(report)
    assert len(output.splitlines()) == 8
    assert "OD02AB1234" not in output and "GATE" not in output
    assert "2026-01-02,1,1,1,0,0,0,120.0" in output
