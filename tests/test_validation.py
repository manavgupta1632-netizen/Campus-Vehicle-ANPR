"""Automated tests for text normalization, registration format validation, and confidence thresholds."""

from __future__ import annotations

from utils import (
    detect_ambiguous_characters,
    evaluate_recognition,
    normalize_plate_text,
    validate_plate_format,
)


def test_lowercase_and_whitespace_normalization() -> None:
    assert normalize_plate_text("  od 02-ab.1234 ") == "OD02AB1234"
    assert normalize_plate_text("mh12 de 1433\n") == "MH12DE1433"
    assert normalize_plate_text(None) == ""
    assert normalize_plate_text("   ") == ""


def test_indian_and_generic_plate_validation() -> None:
    alnum_ok, fmt_ok, reason = validate_plate_format("OD02AB1234", mode="indian")
    assert alnum_ok is True
    assert fmt_ok is True
    assert reason is None

    alnum_ok_bh, fmt_ok_bh, _ = validate_plate_format("22BH1234AA", mode="indian")
    assert alnum_ok_bh is True
    assert fmt_ok_bh is True

    alnum_empty, fmt_empty, _ = validate_plate_format("", mode="indian")
    assert alnum_empty is False
    assert fmt_empty is False

    alnum_only_digits, fmt_only_digits, _ = validate_plate_format("123456", mode="generic")
    assert alnum_only_digits is True
    assert fmt_only_digits is False


def test_invalid_characters_and_short_text() -> None:
    normalized = normalize_plate_text("AB@12!")
    alnum_ok, fmt_ok, _ = validate_plate_format(normalized, mode="indian")
    assert normalized == "AB12"
    assert alnum_ok is True
    assert fmt_ok is False


def test_confidence_thresholds_flag_manual_review() -> None:
    confident = evaluate_recognition(
        raw_text="od 02 ab 1234",
        detection_confidence=0.82,
        ocr_confidence=0.85,
        yolo_threshold=0.40,
        ocr_threshold=0.60,
        validation_mode="indian",
    )
    assert confident.normalized_text == "OD02AB1234"
    assert confident.is_confident is True
    assert confident.needs_manual_review is False

    low_ocr = evaluate_recognition(
        raw_text="OD02AB1234",
        detection_confidence=0.80,
        ocr_confidence=0.45,
        yolo_threshold=0.40,
        ocr_threshold=0.60,
        validation_mode="indian",
    )
    assert low_ocr.is_confident is False
    assert low_ocr.needs_manual_review is True
    assert any("Low OCR confidence" in r for r in low_ocr.review_reasons)

    low_yolo = evaluate_recognition(
        raw_text="OD02AB1234",
        detection_confidence=0.30,
        ocr_confidence=0.90,
        yolo_threshold=0.40,
        ocr_threshold=0.60,
        validation_mode="indian",
    )
    assert low_yolo.is_confident is False
    assert low_yolo.needs_manual_review is True


def test_ambiguous_characters_flagged_without_mutation() -> None:
    res = evaluate_recognition("OD02BS1850", 0.90, 0.90)
    assert res.normalized_text == "OD02BS1850"
    groups = detect_ambiguous_characters(res.normalized_text)
    assert "O/0" in groups
    assert "B/8" in groups
    assert "S/5" in groups


def test_prefix_policy_keeps_raw_text_and_generic_mode():
    reading = evaluate_recognition("AA82545", .98, .99, validation_mode="indian")
    assert reading.needs_manual_review and reading.raw_text == "AA82545"
    assert not evaluate_recognition("AA82545", .98, .99, validation_mode="generic").needs_manual_review
    for text in ("22BH1234AA", "DL3CAF1234", "MH12DE1433"):
        assert not evaluate_recognition(text, .98, .99, validation_mode="indian").needs_manual_review


def test_removed_script_character_requires_review():
    assert evaluate_recognition("\u6d59OD02AB1234", .98, .99).needs_manual_review


def test_review_hints_are_bounded_and_do_not_change_validation():
    from utils import review_candidates

    raw = "ODOZAB1234"
    assert review_candidates(raw) == ["OD02AB1234", "OD0ZAB1234"]
    assert review_candidates("KAOSMN9988")[0] == "KA05MN9988"
    assert review_candidates(raw, "generic") == []
    assert review_candidates("OD02AB1234") == []
    assert review_candidates("ODOSMN99BB") == []
    assert review_candidates("UNREADABLE") == []
    result = evaluate_recognition(raw, .99, .99)
    assert result.normalized_text == raw and result.needs_manual_review
