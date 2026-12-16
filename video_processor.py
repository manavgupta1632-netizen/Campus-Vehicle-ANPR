"""
Video and image processing engine connecting OpenCV, YOLO plate detection,
image cropping/preprocessing, EasyOCR recognition, validation, event processing,
and SQLite persistence.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

import config
from detector import PlateDetection, detect_plates, draw_detections, load_detector
from event_processor import EventDecision, EventProcessor, build_event_processor
from image_processor import extract_and_preprocess_plate, save_plate_evidence
from ocr import district_suggestion, get_ocr_reader, recognize_plate_text
from utils import cleanup_old_evidence, get_logger, get_process_memory_mb, validate_input_extension

logger = get_logger("video_processor")


class VideoInputError(RuntimeError):
    """Raised when an image, video file, or webcam source cannot be opened or read."""


@dataclass
class PlateObservation:
    """Complete recognition and event result for one detected plate in a frame."""

    detection: PlateDetection
    original_crop: Optional[np.ndarray]
    preprocessed_crop: Optional[np.ndarray]
    raw_text: str
    normalized_text: str
    ocr_confidence: float
    decision: EventDecision
    observed_at: Optional[datetime] = None
    source_note: str = ""
    track_id: int = 0
    suggestion: Optional[str] = None


@dataclass
class FrameProcessingResult:
    """Result returned for each processed image or video frame."""

    frame_index: int
    annotated_frame: np.ndarray
    observations: List[PlateObservation] = field(default_factory=list)
    processing_ms: float = 0.0
    yolo_ms: float = 0.0
    ocr_ms: float = 0.0
    fps: float = 0.0
    skipped: bool = False
    total_frames: Optional[int] = None
    detection_count: int = 0
    detections: list[PlateDetection] = field(default_factory=list)


def load_image_file(image_path: Path | str) -> np.ndarray:
    """Validate and load a JPG/JPEG/PNG image file using OpenCV."""
    path = Path(image_path)
    if not path.is_file():
        raise VideoInputError(f"Image file not found: '{path}'")
    if not validate_input_extension(path, "image"):
        raise VideoInputError(
            f"Unsupported image format '{path.suffix}'. Supported: {config.SUPPORTED_IMAGE_EXTENSIONS}"
        )

    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        raise VideoInputError(f"Could not decode image file '{path}'. File may be corrupted.")
    return image


def open_video_capture(source: Path | str | int) -> cv2.VideoCapture:
    """
    Open an MP4 video file or webcam index safely via OpenCV.
    Raises VideoInputError with a clear message if unavailable or unsupported.
    """
    if isinstance(source, int):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            raise VideoInputError(
                f"Unable to open webcam (index {source}). Verify camera permissions and connection."
            )
        return cap

    path = Path(source)
    if not path.is_file():
        raise VideoInputError(f"Video file not found: '{path}'")
    if path.stat().st_size == 0:
        raise VideoInputError(f"Video file '{path.name}' is empty (0 bytes).")
    if not validate_input_extension(path, "video"):
        raise VideoInputError(
            f"Unsupported video format '{path.suffix}'. Supported: {config.SUPPORTED_VIDEO_EXTENSIONS}"
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoInputError(f"Unable to open video '{path}'. The file may be corrupted or unsupported.")
    return cap


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter_area / float(area_a + area_b - inter_area)


@dataclass(frozen=True)
class CrossingLine:
    entry: str
    percent: int = 75

    def __post_init__(self):
        if self.entry not in ("down", "up", "left", "right") or not 5 <= self.percent <= 95:
            raise ValueError("Choose an entry direction and a line position from 5 to 95 percent.")

    def side(self, bbox, shape):
        axis = 0 if self.entry in ("left", "right") else 1
        center = (bbox[axis] + bbox[axis + 2]) / 2
        delta = center / shape[1 - axis] - self.percent / 100
        if abs(delta) <= 0.015:
            return 0
        return 1 if (delta > 0) == (self.entry in ("right", "down")) else -1

    def draw(self, frame):
        h, w = frame.shape[:2]
        x, y = int(w * self.percent / 100), int(h * self.percent / 100)
        horizontal = self.entry in ("down", "up")
        start, end = ((0, y), (w, y)) if horizontal else ((x, 0), (x, h))
        cv2.line(frame, start, end, (80, 240, 245), 3)
        cv2.putText(frame, f"ENTRY: {self.entry.upper()}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (80, 240, 245), 2, cv2.LINE_AA)


@dataclass(eq=False)
class PlateTrack:
    bbox: tuple
    samples: list = field(default_factory=list)
    missed: int = 0
    committed: bool = False
    age: int = 0

    track_id: int = 0
    last_side: int = 0
    crossed: str = ""
    velocity: tuple = (0.0, 0.0)

    def affinity(self, box):
        """Compare observed center with predicted motion in units of plate width."""
        x, y, r, b = self.bbox
        left, top, right, bottom = box
        width = max(1, r - x)
        ratio = (right - left) / width
        if not 0.55 <= ratio <= 1.8:
            return 0
        dx = (left + right - x - r) / 2
        dy = (top + bottom - y - b) / 2
        vx, vy = self.velocity
        distance = np.hypot(dx - vx * self.missed, dy - vy * self.missed) / width
        return max(_compute_iou(self.bbox, box), 1 - distance - abs(1 - ratio) * 0.25)

    def update(self, box):
        self.velocity = tuple(
            (box[i] + box[i+2] - self.bbox[i] - self.bbox[i+2]) / (2 * self.missed)
            for i in (0, 1)
        )
        self.bbox = box
        self.missed = 0

    def vote(self):
        counts = Counter(item.normalized_text for item in self.samples if item.normalized_text)
        best = max(self.samples, key=lambda item: (
            counts[item.normalized_text], item.ocr_confidence, item.detection.detection_confidence
        ))
        return best, counts[best.normalized_text] * 2 > len(self.samples) and len(self.samples) >= 2


class VideoPipeline:
    """
    Reusable ANPR pipeline connecting YOLO detection, OpenCV cropping/preprocessing,
    EasyOCR text recognition, validation, and SQLite event logging.
    """

    def __init__(
        self,
        settings: Optional[config.RuntimeSettings] = None,
        detector: Any = None,
        ocr_reader: Any = None,
        event_processor: Optional[EventProcessor] = None,
        db_path: Optional[Path] = None,
        crossing_line: Optional[CrossingLine] = None,
    ) -> None:
        self.settings = settings or config.load_runtime_settings()
        self.db_path = db_path
        self.detector = detector
        self.ocr_reader = ocr_reader
        self.event_processor = event_processor or build_event_processor(self.settings, db_path=db_path)
        self.tracks: list[PlateTrack] = []
        self.crossing_line = crossing_line
        self.next_id = 1

    def _save(self, item, camera, role, reason="", crossing_role=None):
        note = item.source_note
        if item.decision.validation.needs_manual_review:
            item.suggestion = district_suggestion(item.normalized_text, item.original_crop,
                                                  self.ocr_reader, self.settings.plate_validation_mode)
            if item.suggestion:
                note = f"{note}; Unverified district re-read: {item.suggestion}".lstrip("; ")

        def evidence():
            return save_plate_evidence(item.original_crop, plate_text=item.normalized_text or "UNREADABLE",
                                       camera_id=camera)

        return self.event_processor.process_observation(
            raw_text=item.raw_text, detection_confidence=item.detection.detection_confidence,
            ocr_confidence=item.ocr_confidence, camera_id=camera, fallback_event_type=role,
            crossing_role=crossing_role, observation_time=item.observed_at, review_reason=reason, source_note=note,
            evidence_factory=evidence if self.settings.save_evidence_images and item.original_crop is not None else None,
        )

    def _finish_track(self, track, camera, role, crossing=None):
        best, consensus = track.vote()
        reason = "" if consensus else "No multi-frame majority. Verify the plate."
        support = sum(
            sample.normalized_text == best.normalized_text
            and not sample.decision.validation.needs_manual_review
            for sample in track.samples
        )
        if consensus and not best.decision.validation.needs_manual_review and support < 2:
            reason = "Only one matching frame passed confidence and format checks."
        votes = Counter(sample.normalized_text or "UNREADABLE" for sample in track.samples)
        summary = ", ".join(f"{plate} × {n}" for plate, n in votes.most_common())
        best = replace(best, source_note=f"{best.source_note} · Frame votes: {summary}".strip(" ·"))
        if crossing is not None:
            best = replace(best, observed_at=crossing.observed_at,
                           source_note=f"Crossing {crossing.source_note}; evidence {best.source_note}")
        best = replace(best, source_note=f"Track {track.track_id}; {best.source_note}")
        decision = self._save(best, camera, role, reason, track.crossed or None)
        track.committed = True
        track.samples = [best]
        return replace(best, decision=decision)

    def ensure_models_loaded(self) -> None:
        """Load YOLO plate detector and EasyOCR reader once if not already injected."""
        if self.detector is None:
            self.detector = load_detector(self.settings.resolved_model_path())
        if self.ocr_reader is None:
            self.ocr_reader = get_ocr_reader()

    def process_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        frame_index: int = 0,
        fallback_event_type: Optional[str] = None,
        reuse_recent_bbox_ocr: bool = False,
        finish: bool = False,
        observed_at: Optional[datetime] = None,
        source_note: str = "",
    ) -> FrameProcessingResult:
        """Run the full ANPR pipeline on a single BGR frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise VideoInputError("Received an empty frame for processing.")

        self.ensure_models_loaded()
        start_time = time.perf_counter()

        t_yolo_start = time.perf_counter()
        detections = detect_plates(
            frame,
            detector=self.detector,
            confidence_threshold=self.settings.yolo_confidence,
            imgsz=getattr(self.settings, "yolo_image_size", config.YOLO_IMAGE_SIZE),
        )
        yolo_ms = round((time.perf_counter() - t_yolo_start) * 1000.0, 2)

        observations: List[PlateObservation] = []
        plate_labels: List[Optional[str]] = []
        available = list(self.tracks) if reuse_recent_bbox_ocr else []
        for track in available:
            track.missed += 1
        ocr_elapsed_s = 0.0

        # Give the strongest pairs priority across the frame, independent of YOLO order.
        matches = {}
        pairs = [(t.affinity(d.bbox), i, t) for i, d in enumerate(detections) for t in available]
        for score, i, candidate in sorted(pairs, key=lambda pair: -pair[0]):
            if score >= .25 and i not in matches and candidate in available:
                matches[i] = candidate
                available.remove(candidate)

        for index, det in enumerate(detections):
            crop_result = extract_and_preprocess_plate(
                frame,
                det.bbox,
                prep_config=self.settings.preprocessing,
            )
            if not crop_result.is_valid or crop_result.preprocessed_crop is None:
                if index in matches:
                    available.append(matches[index])
                logger.warning("Skipping invalid plate crop at bbox=%s: %s", det.bbox, crop_result.error)
                plate_labels.append(None)
                continue

            track = None
            if reuse_recent_bbox_ocr:
                track = matches.get(index)
                if track is None:
                    track = PlateTrack(det.bbox, track_id=self.next_id)
                    self.next_id += 1
                    self.tracks.append(track)
                else:
                    track.update(det.bbox)
                track.age += 1
                if self.crossing_line and not track.committed:
                    side = self.crossing_line.side(det.bbox, frame.shape)
                    if side and track.last_side == -side:
                        track.crossed = "ENTRY" if side == 1 else "EXIT"
                    if side:
                        track.last_side = side

            prefix = f"#{track.track_id} {track.crossed} " if track else ""
            if track and track.committed and (self.crossing_line or track.age % 4):
                plate_labels.append(prefix + (track.samples[0].normalized_text or "UNREADABLE"))
                continue
            else:
                t_ocr_start = time.perf_counter()
                ocr_res = recognize_plate_text(
                    crop_result.preprocessed_crop,
                    reader=self.ocr_reader,
                    original_crop=crop_result.original_crop,
                    retry_threshold=self.settings.ocr_confidence,
                )
                ocr_elapsed_s += time.perf_counter() - t_ocr_start

            raw_text = str(ocr_res.get("raw_text", ""))
            normalized_text = str(ocr_res.get("normalized_text", ""))
            ocr_conf = float(ocr_res.get("ocr_confidence", 0.0))

            preview = self.event_processor.process_observation(
                raw_text, det.detection_confidence, ocr_conf, camera_id,
                fallback_event_type=fallback_event_type, preview=True,
            )
            item = PlateObservation(det, crop_result.original_crop, crop_result.preprocessed_crop,
                                    raw_text, normalized_text, ocr_conf, preview, observed_at, source_note)
            item.track_id = track.track_id if track else 0
            if track is None:
                item.decision = self._save(item, camera_id, fallback_event_type)
            elif self.crossing_line:
                track.samples.append(item)
                track.samples = track.samples[-5:]
                if track.crossed:
                    item = self._finish_track(track, camera_id, fallback_event_type, crossing=item)
            elif track.committed:
                # Require two matching fresh reads before replacing a stationary plate.
                if normalized_text and normalized_text != track.samples[0].normalized_text:
                    if len(track.samples) > 1 and track.samples[-1].normalized_text == normalized_text:
                        track.samples = [track.samples[-1], item]
                        item = self._finish_track(track, camera_id, fallback_event_type)
                    else:
                        track.samples = [track.samples[0], item]
                else:
                    track.samples = track.samples[:1]
            else:
                track.samples.append(item)
                if finish or len(track.samples) >= 5 or (len(track.samples) >= 3 and track.vote()[1]):
                    item = self._finish_track(track, camera_id, fallback_event_type)
            observations.append(item)
            plate_labels.append(prefix + (item.normalized_text or "UNREADABLE"))

        for track in available:
            if not self.crossing_line and (finish or track.missed > 2) and not track.committed:
                observations.append(self._finish_track(track, camera_id, fallback_event_type))
        self.tracks = [] if finish else [t for t in self.tracks if t.missed <= 2]

        annotated = draw_detections(frame, detections, plate_labels=plate_labels)
        if self.crossing_line and reuse_recent_bbox_ocr:
            self.crossing_line.draw(annotated)
        elapsed_s = max(1e-6, time.perf_counter() - start_time)
        processing_ms = round(elapsed_s * 1000.0, 2)
        ocr_ms = round(ocr_elapsed_s * 1000.0, 2)
        fps = round(1.0 / elapsed_s, 2)

        return FrameProcessingResult(
            frame_index=frame_index,
            annotated_frame=annotated,
            observations=observations,
            processing_ms=processing_ms,
            yolo_ms=yolo_ms,
            ocr_ms=ocr_ms,
            fps=fps,
            skipped=False,
            detection_count=len(detections),
            detections=detections,
        )

    def process_image_file(
        self,
        image_path: Path | str,
        camera_id: str,
        fallback_event_type: Optional[str] = None,
    ) -> FrameProcessingResult:
        """Load and process a single image file."""
        cleanup_old_evidence(config.EVIDENCE_DIRECTORY, self.settings.evidence_retention_days)
        frame = load_image_file(image_path)
        return self.process_frame(
            frame,
            camera_id=camera_id,
            frame_index=0,
            fallback_event_type=fallback_event_type,
            reuse_recent_bbox_ocr=False,
        )

    def stream_video(
        self,
        source: Path | str | int,
        camera_id: str,
        fallback_event_type: Optional[str] = None,
        frame_skip: Optional[int] = None,
        stop_event: Optional[threading.Event] = None,
        max_frames: Optional[int] = None,
        recording_start: Optional[datetime] = None,
    ) -> Generator[FrameProcessingResult, None, None]:
        """
        Process a recorded MP4 video or webcam stream frame by frame, yielding
        results and guaranteeing OpenCV VideoCapture release on exit or error.
        """
        cleanup_old_evidence(config.EVIDENCE_DIRECTORY, self.settings.evidence_retention_days)
        self.ensure_models_loaded()
        skip = max(1, int(frame_skip if frame_skip is not None else self.settings.frame_skip))

        self.tracks.clear()
        self.next_id = 1
        cap = open_video_capture(source)
        frame_idx = 0
        processed_count = 0
        saved_events_count = 0
        stream_start = time.perf_counter()

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total_frames: Optional[int] = raw_total if (not isinstance(source, int) and raw_total > 0) else None

            size_mb: Optional[float] = None
            if not isinstance(source, int):
                try:
                    size_mb = round(Path(source).stat().st_size / (1024.0 * 1024.0), 2)
                except OSError:
                    size_mb = None

            logger.info(
                "Video processing started | source=%s | size_mb=%s | resolution=%dx%d | "
                "video_fps=%.2f | total_frames=%s | frame_skip=%d | camera=%s | rss_mb=%s",
                source,
                size_mb,
                width,
                height,
                video_fps,
                total_frames,
                skip,
                camera_id,
                get_process_memory_mb(),
            )

            while True:
                if stop_event is not None and stop_event.is_set():
                    logger.info("Video processing cancelled by operator at frame %d.", frame_idx)
                    break

                # Use cap.grab() to advance skipped frames without decoding full BGR arrays
                grabbed = cap.grab()
                if not grabbed:
                    if frame_idx == 0:
                        raise VideoInputError("Video stream ended before any frame could be read.")
                    logger.info("Reached end of video stream after %d frames.", frame_idx)
                    break

                if frame_idx % skip != 0:
                    frame_idx += 1
                    continue

                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    if frame_idx == 0:
                        raise VideoInputError("Video stream failed to decode the initial frame.")
                    logger.warning("Failed to retrieve frame %d; ending stream.", frame_idx)
                    break

                offset = frame_idx / video_fps if video_fps > 0 else None
                timestamp = None
                note = ""
                if not isinstance(source, int):
                    note = f"Video frame {frame_idx}"
                    if offset is not None:
                        note += f" (+{offset:.3f}s)"
                        if recording_start is not None:
                            timestamp = recording_start.astimezone() + timedelta(seconds=offset)
                    if timestamp is None:
                        note += " · processing time"
                result = self.process_frame(
                    frame,
                    camera_id=camera_id,
                    frame_index=frame_idx,
                    fallback_event_type=fallback_event_type,
                    reuse_recent_bbox_ocr=True,
                    observed_at=timestamp or datetime.now().astimezone(),
                    source_note=note,
                    finish=bool((total_frames and frame_idx + skip >= total_frames)
                                or (max_frames and processed_count + 1 >= max_frames)),
                )
                result.total_frames = total_frames

                # Release reference to raw decoded frame immediately
                del frame

                frame_saved = sum(1 for obs in result.observations if obs.decision.action == "saved")
                saved_events_count += frame_saved
                logger.info(
                    "Frame %d | yolo=%.1fms | ocr=%.1fms | total=%.1fms | plates=%d | saved=%d | rss_mb=%s",
                    frame_idx,
                    result.yolo_ms,
                    result.ocr_ms,
                    result.processing_ms,
                    result.detection_count,
                    frame_saved,
                    get_process_memory_mb(),
                )

                yield result

                frame_idx += 1
                processed_count += 1
                if max_frames is not None and processed_count >= max_frames:
                    break
        except VideoInputError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error during video stream processing at frame %d: %s", frame_idx, exc)
            raise
        finally:
            self.tracks.clear()
            cap.release()
            total_elapsed = max(1e-6, time.perf_counter() - stream_start)
            avg_fps = round(processed_count / total_elapsed, 2) if processed_count > 0 else 0.0
            logger.info(
                "Video processing finished & VideoCapture released | source=%s | "
                "analyzed_frames=%d | saved_events=%d | avg_fps=%.2f | elapsed=%.2fs | rss_mb=%s",
                source,
                processed_count,
                saved_events_count,
                avg_fps,
                total_elapsed,
                get_process_memory_mb(),
            )
