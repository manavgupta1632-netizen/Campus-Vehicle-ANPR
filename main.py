"""
Command-line entry point and orchestration helper for offline image/video processing.

Example usage:
    python main.py --source data/sample_videos/entry_gate.mp4 --camera ENTRY_GATE_1
    python main.py --source data/test_images/car1.jpg --camera EXIT_GATE_1
"""

from __future__ import annotations

import argparse
from datetime import datetime
import sys
from pathlib import Path
from typing import Optional

import config
import database
from detector import ModelNotFoundError
from utils import get_logger, setup_logging
from video_processor import CrossingLine, VideoInputError, VideoPipeline

logger = get_logger("main")


def run_cli(
    source_path: Path,
    camera_id: str,
    event_type: Optional[str] = None,
    frame_skip: Optional[int] = None,
    max_frames: Optional[int] = None,
    recording_start: Optional[datetime] = None,
    review_only: bool = False,
    crossing_line: Optional[CrossingLine] = None,
) -> int:
    """Execute the ANPR pipeline on an image or MP4 video from the command line."""
    config.ensure_directories()
    database.initialize_database()
    settings = config.load_runtime_settings()
    pipeline = VideoPipeline(settings=settings, crossing_line=crossing_line)

    pipeline.event_processor.require_manual_review_for_all = review_only
    suffix = source_path.suffix.lower()
    try:
        if suffix in config.SUPPORTED_IMAGE_EXTENSIONS:
            result = pipeline.process_image_file(
                source_path,
                camera_id=camera_id,
                fallback_event_type=event_type,
            )
            print(f"Processed image '{source_path}' in {result.processing_ms:.1f} ms")
            if not result.observations:
                print("No license plates detected.")
            for obs in result.observations:
                print(
                    f"  Plate: {obs.normalized_text or 'UNREADABLE'} | "
                    f"YOLO={obs.detection.detection_confidence:.2f} | "
                    f"OCR={obs.ocr_confidence:.2f} | "
                    f"Action={obs.decision.action} ({obs.decision.review_status})"
                )
            return 0

        if suffix in config.SUPPORTED_VIDEO_EXTENSIONS:
            total_frames = 0
            total_events = 0
            for result in pipeline.stream_video(
                source_path,
                camera_id=camera_id,
                fallback_event_type=event_type,
                frame_skip=frame_skip,
                max_frames=max_frames,
                recording_start=recording_start,
            ):
                total_frames += 1
                for obs in result.observations:
                    if obs.decision.action == "saved":
                        total_events += 1
                    print(
                        f"[Frame {result.frame_index}, track {obs.track_id}] "
                        f"Plate={obs.normalized_text or 'UNREADABLE'} | "
                        f"YOLO={obs.detection.detection_confidence:.2f} | "
                        f"OCR={obs.ocr_confidence:.2f} | "
                        f"{obs.decision.reason}"
                    )
            print(f"Completed video processing: {total_frames} frames analyzed, {total_events} events saved.")
            return 0

        print(f"Unsupported file type: '{suffix}'. Use JPG/PNG images or MP4 videos.")
        return 1
    except ModelNotFoundError as exc:
        print(f"\n[MODEL MISSING]\n{exc}\n")
        return 2
    except VideoInputError as exc:
        print(f"\n[INPUT ERROR]\n{exc}\n")
        return 1
    except Exception as exc:
        logger.exception("Unexpected error during CLI processing: %s", exc)
        print(f"\n[ERROR] {exc}\n")
        return 1


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart University Vehicle Number Plate Recognition CLI Processor"
    )
    parser.add_argument("--source", required=True, type=Path, help="Path to input image or MP4 video")
    parser.add_argument(
        "--camera",
        default=config.DEFAULT_CAMERA_ID,
        help="Configured camera/source ID (e.g. ENTRY_GATE_1 or EXIT_GATE_1)",
    )
    parser.add_argument(
        "--event-type",
        default=None,
        choices=["ENTRY", "EXIT"],
        help="Optional fallback event type if camera ID is custom",
    )
    parser.add_argument("--frame-skip", type=int, default=None, help="Process every Nth video frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum processed frames")
    parser.add_argument("--recording-start", type=datetime.fromisoformat,
                        help="ISO recording start time. Naive times are interpreted as local.")
    parser.add_argument("--review-only", action="store_true", help="Require review for every saved reading")
    parser.add_argument("--entry-direction", choices=["up", "down", "left", "right"],
                        help="Enable crossing-only video mode with this movement mapped to ENTRY")
    parser.add_argument("--line-percent", type=int, default=75)
    args = parser.parse_args(argv)
    if not 5 <= args.line_percent <= 95:
        parser.error("--line-percent must be between 5 and 95")
    if args.entry_direction and args.source.suffix.lower() not in config.SUPPORTED_VIDEO_EXTENSIONS:
        parser.error("Line crossing requires video")
    return args


if __name__ == "__main__":
    setup_logging()
    args = parse_args()
    sys.exit(
        run_cli(
            source_path=args.source,
            camera_id=args.camera,
            event_type=args.event_type,
            frame_skip=args.frame_skip,
            max_frames=args.max_frames,
            recording_start=args.recording_start,
            review_only=args.review_only,
            crossing_line=CrossingLine(args.entry_direction, args.line_percent) if args.entry_direction else None,
        )
    )
