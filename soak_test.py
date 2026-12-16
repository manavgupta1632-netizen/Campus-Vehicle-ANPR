"""Replay local clips with shared models and an isolated database for each pass."""
import argparse
import csv
import logging
import tempfile
import time
from pathlib import Path
from math import isfinite

import cv2

import config
from utils import get_process_memory_mb
from video_processor import VideoPipeline


def replay(sources, minutes, skip, report):
    if not isfinite(minutes) or minutes <= 0 or skip < 1 or not sources:
        raise ValueError("Duration and sampling interval must be positive")
    settings = config.load_runtime_settings()
    settings.save_evidence_images = False
    settings.evidence_retention_days = 0
    models = VideoPipeline(settings=settings)
    models.ensure_models_loaded()
    elapsed = 0
    index = 0
    report.parent.mkdir(exist_ok=True, parents=True)
    with report.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pass", "clip", "source_seconds", "elapsed_seconds", "frames",
                         "detections", "events", "pending", "peak_rss_mb", "end_rss_mb"])
        while elapsed < minutes * 60:
            clip = index % len(sources)
            path = sources[clip]
            cap = cv2.VideoCapture(str(path))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()
            if count <= 0 or fps <= 0:
                raise ValueError("Missing video length or frame rate")
            frames = detections = events = pending = 0
            peak = 0
            start = time.perf_counter()
            with tempfile.TemporaryDirectory() as tmp:
                pipeline = VideoPipeline(settings, models.detector, models.ocr_reader,
                                         db_path=Path(tmp) / "events.db")
                for result in pipeline.stream_video(path, config.DEFAULT_CAMERA_ID,
                                                     fallback_event_type="ENTRY", frame_skip=skip):
                    frames += 1
                    detections += result.detection_count
                    for obs in result.observations:
                        if obs.decision.action == "saved":
                            events += 1
                            pending += int(obs.decision.review_status == "pending")
                    peak = max(peak, get_process_memory_mb() or 0)
                del pipeline
                if frames:
                    del result
            if frames != (count + skip - 1) // skip:
                raise RuntimeError(f"Unexpected frame count on pass {index+1}")
            elapsed += count / fps
            index += 1
            writer.writerow([index, clip+1, round(elapsed, 3), round(time.perf_counter()-start, 3),
                             frames, detections, events, pending, peak, get_process_memory_mb()])
            stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--minutes", type=float, default=15, help="Cumulative source minutes")
    parser.add_argument("--skip", type=int, default=30)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    replay(args.sources, args.minutes, args.skip, args.report)
