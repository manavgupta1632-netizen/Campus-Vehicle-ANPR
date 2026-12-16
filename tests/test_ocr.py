"""Automated tests for EasyOCR wrapper and text extraction using mocked readers."""

from __future__ import annotations

import numpy as np

from ocr import recognize_plate_text


class MockOCRReader:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def readtext(self, image, detail=1, paragraph=False):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        val = self.responses[idx]
        if isinstance(val, Exception):
            raise val
        return val


def test_empty_crop_returns_empty_result() -> None:
    res = recognize_plate_text(np.array([], dtype=np.uint8), reader=MockOCRReader([[]]))
    assert res["raw_text"] == ""
    assert res["normalized_text"] == ""
    assert res["ocr_confidence"] == 0.0


def test_empty_ocr_output_handled_gracefully() -> None:
    dummy_crop = np.zeros((40, 120, 3), dtype=np.uint8)
    res = recognize_plate_text(dummy_crop, reader=MockOCRReader([[]]))
    assert res["raw_text"] == ""
    assert res["normalized_text"] == ""
    assert res["ocr_confidence"] == 0.0


def test_multiline_plate_normalization_and_confidence() -> None:
    dummy_crop = np.zeros((80, 160, 3), dtype=np.uint8)
    mock_output = [
        ([[10, 45], [140, 45], [140, 75], [10, 75]], "ab 1234", 0.80),
        ([[10, 5], [120, 5], [120, 35], [10, 35]], "od-02", 0.90),
    ]
    res = recognize_plate_text(dummy_crop, reader=MockOCRReader([mock_output]))
    assert res["raw_text"] == "od-02 ab 1234"
    assert res["normalized_text"] == "OD02AB1234"
    assert 0.80 <= res["ocr_confidence"] <= 0.90


def test_original_crop_fallback_used_when_preprocessed_fails() -> None:
    prep_crop = np.zeros((40, 120), dtype=np.uint8)
    orig_crop = np.zeros((40, 120, 3), dtype=np.uint8)
    mock_reader = MockOCRReader(
        [
            [],
            [([[5, 5], [110, 5], [110, 35], [5, 35]], "KA05MN9988", 0.91)],
        ]
    )
    res = recognize_plate_text(prep_crop, reader=mock_reader, original_crop=orig_crop)
    assert res["normalized_text"] == "KA05MN9988"
    assert res["ocr_confidence"] == 0.91


def test_ocr_exception_does_not_crash() -> None:
    dummy_crop = np.zeros((40, 120, 3), dtype=np.uint8)
    res = recognize_plate_text(dummy_crop, reader=MockOCRReader([RuntimeError("Simulated OCR failure")]))
    assert res["normalized_text"] == ""
    assert "error" in res


def test_retry_uses_configured_threshold():
    crop = np.zeros((40, 120), dtype=np.uint8)
    box = [[0, 0], [100, 0], [100, 30], [0, 30]]
    reader = MockOCRReader([[(box, "OD02AB123B", .59)], [(box, "OD02AB1238", .93)]])
    result = recognize_plate_text(crop, reader, crop, retry_threshold=.6)
    assert result["raw_text"] == "OD02AB1238"
    assert reader.calls == 2


def test_district_rescan_requires_complete_segmentation():
    from unittest.mock import Mock
    from ocr import district_suggestion

    reader = Mock()
    reader.recognize.return_value = ["02"]
    crop = np.full((60, 220), 255, np.uint8)
    for x in range(10, 210, 20):
        crop[12:48, x:x+10] = 0
    assert district_suggestion("ODOZAB1234", crop, reader) == "OD02AB1234"
    assert district_suggestion("OD02AB1234", crop, reader) is None
    assert district_suggestion("ODOZAB1234", crop, reader, "generic") is None
    assert district_suggestion("ODOZAB1234", crop[:, :180], reader) is None
    reader.recognize.assert_called_once()
    reader.recognize.return_value = ["O2"]
    assert district_suggestion("ODOZAB1234", crop, reader) is None
    reader.recognize.return_value = ["3"]
    assert district_suggestion("DLSCAF1234", crop, reader) == "DL3CAF1234"
