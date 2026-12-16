"""
Video and image processing engine connecting OpenCV, YOLO plate detection,
image cropping/preprocessing, EasyOCR recognition, validation, event processing,
and SQLite persistence.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

import config
from detector import PlateDetection, detect_plates, draw_detections, load_detector
from event_processor import EventDecision, EventProcessor, build_event_processor
from image_processor import extract_and_preprocess_plate, save_plate_evidence
from ocr import get_ocr_reader, recognize_plate_text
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
    ) -> None:
        self.settings = settings or config.load_runtime_settings()
        self.db_path = db_path
        self.detector = detector
        self.ocr_reader = ocr_reader
        self.event_processor = event_processor or build_event_processor(self.settings, db_path=db_path)
        self._last_plate_cache: List[Tuple[Tuple[int, int, int, int], str, float]] = []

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
        new_cache: List[Tuple[Tuple[int, int, int, int], str, float]] = []
        ocr_elapsed_s = 0.0

        for det in detections:
            crop_result = extract_and_preprocess_plate(
                frame,
                det.bbox,
                prep_config=self.settings.preprocessing,
            )
            if not crop_result.is_valid or crop_result.preprocessed_crop is None:
                logger.warning("Skipping invalid plate crop at bbox=%s: %s", det.bbox, crop_result.error)
                plate_labels.append(None)
                continue

            # Optional optimization for video: reuse recent OCR when bbox is nearly stationary
            cached_hit: Optional[Tuple[str, float]] = None
            if reuse_recent_bbox_ocr and self._last_plate_cache:
                for prev_bbox, prev_text, prev_conf in self._last_plate_cache:
                    if prev_text and _compute_iou(det.bbox, prev_bbox) >= 0.85:
                        cached_hit = (prev_text, prev_conf)
                        break

            if cached_hit is not None:
                ocr_res = {
                    "raw_text": cached_hit[0],
                    "normalized_text": cached_hit[0],
                    "ocr_confidence": cached_hit[1],
                }
            else:
                t_ocr_start = time.perf_counter()
                ocr_res = recognize_plate_text(
                    crop_result.preprocessed_crop,
                    reader=self.ocr_reader,
                    original_crop=crop_result.original_crop,
                )
                ocr_elapsed_s += time.perf_counter() - t_ocr_start

            raw_text = str(ocr_res.get("raw_text", ""))
            normalized_text = str(ocr_res.get("normalized_text", ""))
            ocr_conf = float(ocr_res.get("ocr_confidence", 0.0))

            if normalized_text:
                new_cache.append((det.bbox, normalized_text, ocr_conf))

            evidence_path: Optional[str] = None
            if self.settings.save_evidence_images and crop_result.original_crop is not None:
                evidence_path = save_plate_evidence(
                    crop_result.original_crop,
                    plate_text=normalized_text or "UNREADABLE",
                    camera_id=camera_id,
                )

            decision = self.event_processor.process_observation(
                raw_text=raw_text,
                detection_confidence=det.detection_confidence,
                ocr_confidence=ocr_conf,
                camera_id=camera_id,
                evidence_path=evidence_path,
                fallback_event_type=fallback_event_type,
            )

            observations.append(
                PlateObservation(
                    detection=det,
                    original_crop=crop_result.original_crop,
                    preprocessed_crop=crop_result.preprocessed_crop,
                    raw_text=raw_text,
                    normalized_text=normalized_text,
                    ocr_confidence=ocr_conf,
                    decision=decision,
                )
            )
            plate_labels.append(normalized_text if normalized_text else "UNREADABLE")

        if reuse_recent_bbox_ocr:
            self._last_plate_cache = new_cache

        annotated = draw_detections(frame, detections, plate_labels=plate_labels)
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
    ) -> Generator[FrameProcessingResult, None, None]:
        """
        Process a recorded MP4 video or webcam stream frame by frame, yielding
        results and guaranteeing OpenCV VideoCapture release on exit or error.
        """
        cleanup_old_evidence(config.EVIDENCE_DIRECTORY, self.settings.evidence_retention_days)
        self.ensure_models_loaded()
        skip = max(1, int(frame_skip if frame_skip is not None else self.settings.frame_skip))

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

                result = self.process_frame(
                    frame,
                    camera_id=camera_id,
                    frame_index=frame_idx,
                    fallback_event_type=fallback_event_type,
                    reuse_recent_bbox_ocr=True,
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
                    len(result.observations),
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
