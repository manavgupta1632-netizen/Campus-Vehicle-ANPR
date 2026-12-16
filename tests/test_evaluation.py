"""Deterministic tests for benchmark accounting without model weights."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from evaluate import labelled_images, metrics, score, synthetic_images

BOX = [0, 0, 100, 40]
LABEL = {"box": BOX, "text": "OD02AB1234"}


def prediction(text="OD02AB1234", bbox=BOX, status="confirmed"):
    return SimpleNamespace(normalized_text=text, detection=SimpleNamespace(
        bbox=bbox, detection_confidence=.9), decision=SimpleNamespace(review_status=status))


def test_duplicate_prediction_is_not_a_second_match():
    result = metrics(score([LABEL], [prediction(), prediction(), prediction(bbox=[110, 0, 180, 40])]))
    assert result["matched"] == 1
    assert result["duplicate_boxes"] == 1
    assert result["false_positives"] == result["false_confirmations"] == 2
    assert result["f1"] == .5


def test_partial_and_incorrect_reads():
    labels = [LABEL, {"box": [200, 0, 300, 40], "text": "KA01MN1234"}]
    result = metrics(score(labels, [prediction("OD02AB123B")]))
    assert result["missed"] == 1
    assert result["false_confirmations"] == 1
    assert result["exact_ocr_matched"] == 0
    result = metrics(score(labels, [prediction(status="pending")]))
    assert result["exact_ocr_matched"] == 1
    assert result["exact_end_to_end"] == .5
    assert result["review_rate"] == 1


def test_no_labels_or_predictions():
    result = metrics(score([], []))
    for metric in ("precision", "recall", "exact_ocr_matched", "f1", "review_rate"):
        assert result[metric] is None
    assert metrics(score([LABEL], []))["f1"] == 0


def test_reject_out_of_bounds_and_duplicate_images(tmp_path):
    path = tmp_path / "images.json"
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((50, 120, 3), dtype=np.uint8))
    row = {"image": "a.png", "plates": [LABEL]}
    path.write_text(json.dumps([row, row]))
    with pytest.raises(ValueError, match="Repeated"):
        list(labelled_images(path))
    row["plates"] = [{"box": [0, 0, 121, 45], "text": "OD02AB1234"}]
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="outside"):
        list(labelled_images(path))


def test_synthetic_set_has_negative_control():
    rows = list(synthetic_images())
    assert len(rows) == 13
    assert sum(len(labels) for _, labels in rows) == 12
    assert rows[-1][1] == []


def test_detected_box_with_invalid_crop_is_ocr_miss():
    result = metrics(score([LABEL], [], [prediction().detection]))
    assert result["recall"] == 1
    assert result["exact_ocr_matched"] == 0
    assert result["review_rate"] is None


def test_suggestions_do_not_inflate_ocr_accuracy():
    reading = prediction("ODOZAB1234", status="pending")
    reading.suggestion = "OD02AB1234"
    result = metrics(score([LABEL], [reading]))
    assert result["correct_district_suggestions"] == 1
    assert result["exact_ocr_matched"] == result["exact_end_to_end"] == 0
    assert result["review_rate"] == 1
