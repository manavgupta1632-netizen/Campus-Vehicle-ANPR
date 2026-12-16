"""Score the local detector and OCR against independently labelled images."""
import argparse
import json
import logging
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import config
from utils import normalize_plate_text
from video_processor import VideoPipeline, _compute_iou, load_image_file


def ratio(a, b):
    return round(a / b, 4) if b else None


def score(labels, predictions, detections=None):
    """Greedy one-to-one matching in descending detector confidence at IoU >= 0.5."""
    observations = {id(obs.detection): obs for obs in predictions}
    if detections is None:
        detections = [obs.detection for obs in predictions]
    counts = Counter(expected=len(labels), predicted=len(detections), readings=len(predictions))
    available = set(range(len(labels)))
    for detection in sorted(detections, key=lambda d: -d.detection_confidence):
        obs = observations.get(id(detection))
        review = obs is None or obs.decision.review_status != "confirmed"
        counts["review"] += int(review and obs is not None)
        options = [(_compute_iou(detection.bbox, labels[i]["box"]), i) for i in available]
        overlap, index = max(options, default=(0, None))
        if overlap < .5:
            counts["duplicate_boxes"] += int(any(
                _compute_iou(detection.bbox, label["box"]) >= .5 for label in labels
            ))
            counts["false_confirmations"] += int(not review)
            continue
        available.remove(index)
        counts["matched"] += 1
        correct = obs is not None and obs.normalized_text == normalize_plate_text(labels[index]["text"])
        counts["exact"] += int(correct)
        suggestion = getattr(obs, "suggestion", None)
        if suggestion:
            counts["suggestions"] += 1
            counts["correct_suggestions"] += int(suggestion == normalize_plate_text(labels[index]["text"]))
        counts["false_confirmations"] += int(not correct and not review)
    return counts


def metrics(counts):
    tp, truth, detected = counts["matched"], counts["expected"], counts["predicted"]
    return {
        "images": counts["images"], "labelled_plates": truth, "predictions": detected,
        "matched": tp, "missed": truth-tp, "false_positives": detected-tp,
        "precision": ratio(tp, detected), "recall": ratio(tp, truth),
        "f1": ratio(2*tp, truth+detected), "exact_ocr_matched": ratio(counts["exact"], tp),
        "exact_end_to_end": ratio(counts["exact"], truth),
        "duplicate_boxes": counts["duplicate_boxes"], "review_rate": ratio(counts["review"], counts["readings"]),
        "false_confirmations": counts["false_confirmations"],
        "district_suggestions_on_matches": counts["suggestions"],
        "correct_district_suggestions": counts["correct_suggestions"],
    }


def labelled_images(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply a nonempty list of labelled images.")
    seen = set()
    for row in rows:
        path = (manifest.parent / row["image"]).resolve()
        if path in seen:
            raise ValueError("Repeated image in manifest")
        seen.add(path)
        image = load_image_file(path)
        height, width = image.shape[:2]
        labels = row["plates"]
        if not isinstance(labels, list):
            raise ValueError("Use a list of plates or [] for a verified negative.")
        for label in labels:
            x, y, right, bottom = label["box"]
            if not (0 <= x < right <= width and 0 <= y < bottom <= height):
                raise ValueError("Plate box outside image")
            text = label["text"]
            if not isinstance(text, str) or not text.isascii() or not normalize_plate_text(text):
                raise ValueError("Supply a verified Latin-script plate label")
        yield image, labels


def synthetic_images():
    """Small reproducible diagnostic set, deliberately distinct from field data."""
    for text in ("OD02AB1234", "MH12DE1433", "KA05MN9988", "DL3CAF1234"):
        for scale, brightness in ((1, 250), (.5, 250), (.75, 140)):
            image = np.full((480, 800, 3), 105, np.uint8)
            width, height = round(370*scale), round(80*scale)
            left, top = 400-width//2, 320-height//2
            plate = np.full((80, 370, 3), brightness, np.uint8)
            cv2.putText(plate, text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.rectangle(image, (left-4, top-4), (left+width+4, top+height+4), (10, 10, 10), -1)
            image[top:top+height, left:left+width] = cv2.resize(plate, (width, height))
            yield image, [{"box": [left, top, left+width, top+height], "text": text}]
    yield np.full((480, 800, 3), 105, np.uint8), []


def challenge_images():
    """Separate font, plate strings, scale and mild blur for regression checks."""
    for text in ("TN09AR6821", "GJ18CP3472", "UP32BN4786", "RJ14DK6503",
                 "PB08AT3279", "WB26CE5047", "DL7CBT6149", "HR51MN2916"):
        for width in (340, 210):
            plate = np.full((90, 420, 3), 226, np.uint8)
            font = cv2.FONT_HERSHEY_DUPLEX
            scale = 380 / cv2.getTextSize(text, font, 1, 2)[0][0]
            cv2.putText(plate, text, (18, 65), font, scale, (18, 18, 18), 3, cv2.LINE_AA)
            height = round(width * 90 / 420)
            plate = cv2.resize(plate, (width, height), interpolation=cv2.INTER_AREA)
            frame = np.full((480, 800, 3), 92, np.uint8)
            x, y = 400 - width // 2, 280
            frame[y-4:y+height+4, x-4:x+width+4] = 20
            frame[y:y+height, x:x+width] = cv2.GaussianBlur(plate, (3, 3), .6)
            yield frame, [{"box": [x, y, x+width, y+height], "text": text}]


def evaluate(images):
    settings = config.load_runtime_settings()
    settings.save_evidence_images = False
    settings.duplicate_cooldown_seconds = 0
    counts = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = VideoPipeline(settings=settings, db_path=Path(tmp) / "evaluation.db")
        for image, labels in images:
            result = pipeline.process_frame(image, config.DEFAULT_CAMERA_ID, fallback_event_type="ENTRY")
            counts.update(score(labels, result.observations, result.detections))
            counts["images"] += 1
    return metrics(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--challenge", action="store_true")
    source.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    logging.disable(logging.INFO)
    if args.synthetic:
        dataset, images = "synthetic", synthetic_images()
    elif args.challenge:
        dataset, images = "challenge", challenge_images()
    else:
        dataset, images = "user-labelled", labelled_images(args.manifest)
    print(json.dumps({"dataset": dataset,
                      **evaluate(images)}, indent=2))
