"""Automated tests for detector error handling, image preprocessing, and video pipeline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import config
import database
from detector import ModelNotFoundError, detect_plates, draw_detections, load_detector
from event_processor import EventProcessor
from image_processor import extract_and_preprocess_plate, validate_bbox
from video_processor import VideoInputError, VideoPipeline


class _FakeBoxes:
    def __init__(self, coords, confs, classes):
        self.xyxy = np.array(coords, dtype=float)
        self.conf = np.array(confs, dtype=float)
        self.cls = np.array(classes, dtype=float)


class _FakeYOLO:
    def predict(self, source, conf=0.4, device="cpu", verbose=False):
        boxes = _FakeBoxes(
            coords=[[60, 80, 260, 140]],
            confs=[0.91],
            classes=[0],
        )
        return [SimpleNamespace(boxes=boxes, names={0: "license_plate"})]


class _FakeOCR:
    def readtext(self, image, detail=1, paragraph=False):
        return [([[5, 5], [150, 5], [150, 45], [5, 45]], "OD 02 AB 1234", 0.93)]


def test_missing_model_raises_clear_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(ModelNotFoundError):
        load_detector(missing)


def test_bbox_validation_and_preprocessing() -> None:
    frame = np.full((240, 320, 3), 200, dtype=np.uint8)
    assert validate_bbox((10, 10, 5, 5), frame.shape) is None
    clamped = validate_bbox((-10, -5, 150, 80), frame.shape)
    assert clamped == (0, 0, 150, 80)

    result = extract_and_preprocess_plate(frame, (50, 50, 180, 100))
    assert result.is_valid is True
    assert result.original_crop is not None
    assert result.preprocessed_crop is not None
    assert result.preprocessed_crop.shape[1] >= config.PreprocessingConfig().min_width_px


def test_mocked_detector_and_draw_detections() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = detect_plates(frame, detector=_FakeYOLO(), confidence_threshold=0.40)
    assert len(detections) == 1
    assert detections[0].bbox == (60, 80, 260, 140)
    annotated = draw_detections(frame, detections, plate_labels=["OD02AB1234"])
    assert annotated.shape == frame.shape


def test_video_pipeline_on_synthetic_mp4(tmp_path: Path) -> None:
    video_path = tmp_path / "sample_gate.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    for i in range(6):
        img = np.full((240, 320, 3), 240, dtype=np.uint8)
        cv2.rectangle(img, (60, 80), (260, 140), (20, 20, 20), 2)
        cv2.putText(img, "OD02AB1234", (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        writer.write(img)
    writer.release()

    db_path = tmp_path / "pipeline.db"
    database.initialize_database(db_path)

    settings = config.RuntimeSettings(save_evidence_images=False, frame_skip=2)
    ep = EventProcessor(db_path=db_path, duplicate_cooldown_seconds=60)
    pipeline = VideoPipeline(
        settings=settings,
        detector=_FakeYOLO(),
        ocr_reader=_FakeOCR(),
        event_processor=ep,
        db_path=db_path,
    )

    results = list(pipeline.stream_video(video_path, camera_id="ENTRY_GATE_1", frame_skip=2))
    assert len(results) == 3
    events = database.get_all_events(db_path=db_path)
    # 3 analyzed frames of the same plate within cooldown should produce exactly 1 saved event!
    assert len(events) == 1
    assert events[0]["plate_number"] == "OD02AB1234"
    assert events[0]["event_type"] == "ENTRY"


def test_invalid_video_path_raises_video_input_error(tmp_path: Path) -> None:
    pipeline = VideoPipeline(detector=_FakeYOLO(), ocr_reader=_FakeOCR())
    with pytest.raises(VideoInputError):
        list(pipeline.stream_video(tmp_path / "missing.mp4", camera_id="ENTRY_GATE_1"))


@pytest.mark.parametrize("readings,expected,status", [
    (["OD02AB1238", "OD02AB1234", "OD02AB1234"], "OD02AB1234", "confirmed"),
    (["OD02AB1238", "OD02AB1234", "OD02AB1235"], "OD02AB1238", "pending"),
    (["OD02AB1234"], "OD02AB1234", "pending"),
])
def test_moving_plate_vote(tmp_path, monkeypatch, readings, expected, status):
    import video_processor
    from datetime import datetime

    db = tmp_path / "votes.db"
    database.initialize_database(db)
    saved = []
    monkeypatch.setattr(video_processor, "save_plate_evidence",
                        lambda *args, **kwargs: saved.append(kwargs["plate_text"]) or "sample.jpg")
    pipeline = VideoPipeline(settings=config.RuntimeSettings(save_evidence_images=True),
                             detector=_FakeYOLO(), ocr_reader=_FakeOCR(), db_path=db)
    for i, text in enumerate(readings):
        x = 30 + i * 70
        box = SimpleNamespace(bbox=(x, 60, x + 150, 110), detection_confidence=.9)
        monkeypatch.setattr(video_processor, "detect_plates", lambda *args, **kwargs: [box])
        monkeypatch.setattr(video_processor, "draw_detections", lambda frame, *args, **kwargs: frame)
        monkeypatch.setattr(video_processor, "recognize_plate_text", lambda *args, **kwargs: {
            "raw_text": text, "normalized_text": text, "ocr_confidence": .91,
        })
        pipeline.process_frame(np.zeros((200, 400, 3), dtype=np.uint8), "ENTRY_GATE_1",
                               reuse_recent_bbox_ocr=True, finish=i == len(readings) - 1,
                               observed_at=datetime(2025, 1, 3, 10, 2, i).astimezone())
    rows = database.get_all_events(db_path=db)
    assert len(rows) == 1
    assert rows[0]["event_time"].startswith("2025-01-03")
    assert rows[0]["plate_number"] == expected
    assert rows[0]["review_status"] == status
    assert saved == [expected]
    assert not pipeline.tracks


def test_vote_requires_two_independently_confident_reads(tmp_path, monkeypatch):
    import video_processor

    db = tmp_path / "support.db"
    database.initialize_database(db)
    pipeline = VideoPipeline(settings=config.RuntimeSettings(save_evidence_images=False),
                             detector=_FakeYOLO(), ocr_reader=_FakeOCR(), db_path=db)
    readings = iter([("OD02AB1234", .99), ("OD02AB1234", .31), ("OD02AB1238", .95)])

    def recognize(*args, **kwargs):
        text, score = next(readings)
        return dict(raw_text=text, normalized_text=text, ocr_confidence=score)

    monkeypatch.setattr(video_processor, "recognize_plate_text", recognize)
    for i in range(3):
        pipeline.process_frame(np.zeros((200, 400, 3), dtype=np.uint8), "ENTRY_GATE_1",
                               reuse_recent_bbox_ocr=True, finish=i == 2)
    row, = database.get_pending_reviews(db)
    assert "Only one matching frame" in row["review_notes"]
    assert "OD02AB1234 × 2" in row["review_notes"]
    assert "OD02AB1238 × 1" in row["review_notes"]


@pytest.mark.parametrize("entry,positions,expected", [
    ("down", [80, 99, 102, 120, 95, 80], ["ENTRY"]),
    ("up", [80, 100, 120], ["EXIT"]),
    ("right", [80, 100, 120], ["ENTRY"]),
    ("left", [80, 100, 120], ["EXIT"]),
    ("down", [80, 99, 101, 98], []),
    ("down", [120, 120, 120], []),
])
def test_crossing_mode(tmp_path, monkeypatch, entry, positions, expected):
    import video_processor as v
    db = tmp_path / "lines.db"
    database.initialize_database(db)
    pipeline = VideoPipeline(settings=config.RuntimeSettings(save_evidence_images=False),
                             detector=_FakeYOLO(), ocr_reader=_FakeOCR(), db_path=db,
                             crossing_line=v.CrossingLine(entry, 50))
    ids = set()
    for index, pos in enumerate(positions):
        box = SimpleNamespace(bbox=(pos-50, pos-16, pos+50, pos+16), detection_confidence=.95)
        monkeypatch.setattr(v, "detect_plates", lambda *args, **kwargs: [box])
        monkeypatch.setattr(v, "draw_detections", lambda frame, *args, **kwargs: frame)
        result = pipeline.process_frame(np.zeros((200, 200, 3), dtype=np.uint8), "ENTRY_GATE_1",
                                        reuse_recent_bbox_ocr=True, finish=index == len(positions)-1)
        ids.update(o.track_id for o in result.observations)
    assert ids == {1}
    rows = database.get_all_events(db_path=db)
    assert [r["event_type"] for r in rows] == expected
    assert all("Track 1" in r["review_notes"] for r in rows)


def test_district_suggestion_preserves_pending_record(tmp_path, monkeypatch):
    import video_processor as video

    db = tmp_path / "suggestions.db"
    pipeline = VideoPipeline(settings=config.RuntimeSettings(save_evidence_images=False),
                             detector=_FakeYOLO(), ocr_reader=_FakeOCR(), db_path=db)
    monkeypatch.setattr(video, "recognize_plate_text", lambda *a, **kw: dict(
        raw_text="ODOZ AB1234", normalized_text="ODOZAB1234", ocr_confidence=.99))
    monkeypatch.setattr(video, "district_suggestion", lambda *a: "OD02AB1234")
    result = pipeline.process_frame(np.zeros((200, 400, 3), np.uint8), "ENTRY_GATE_1")
    assert result.observations[0].suggestion == "OD02AB1234"
    row, = database.get_pending_reviews(db)
    assert row["plate_number"] == "ODOZAB1234"
    assert row["raw_ocr_text"] == "ODOZ AB1234"
    assert "Unverified district re-read: OD02AB1234" in row["review_notes"]
