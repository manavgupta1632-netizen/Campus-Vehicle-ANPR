# System Architecture

## 1. Overview

The **Smart University Vehicle Number Plate Recognition and Entry/Exit Monitoring System** is structured as a modular Python pipeline backed by local SQLite storage and a multi-page Streamlit monitoring interface.

Each stage of the computer-vision and event-logging workflow is isolated into a dedicated module so components can be developed, tested, and maintained independently.

---

## 2. High-Level Pipeline

```text
Input (JPG/PNG Image, MP4 Video, or Optional Webcam)
   │
   ▼
OpenCV Frame Capture (video_processor.py)
   │
   ▼
Plate-Specific YOLO Detector (detector.py)
   │
   ▼
Bounding-Box Validation & Cropping + Preprocessing (image_processor.py)
   │
   ▼
EasyOCR Registration Text Recognition (ocr.py)
   │
   ▼
Normalization, Format Validation & Confidence Checks (utils.py)
   │
   ▼
Gate Role Mapping (ENTRY/EXIT) & Cooldown Deduplication (event_processor.py)
   │
   ▼
SQLite Persistence + Audit Log (database.py)
   │
   ▼
Streamlit Multi-Page Security Dashboard (dashboard.py / app.py)
```

---

## 3. Module Responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Centralizes `pathlib.Path` directories, `.env` overrides, default thresholds, and safe JSON `RuntimeSettings` persistence (`database/runtime_settings.json`). |
| `utils.py` | Configures rotating file logging (`logs/application.log`), ISO 8601 timezone timestamps, plate text normalization, Indian/generic format validation, confidence evaluation, ambiguous character flagging, and evidence retention cleanup. |
| `database.py` | Initializes SQLite schema (`vehicles`, `vehicle_events`, `review_audit_log`), executes parameterized queries, computes dashboard metrics, supports CSV export, and records operator review audits. |
| `detector.py` | Loads a license-plate-specific Ultralytics YOLO `.pt` model (`models/license_plate_detector.pt`), selects CUDA/CPU automatically, extracts bounding boxes and confidences, and draws annotated overlays. Raises `ModelNotFoundError` if weights are missing without substituting a general detector. |
| `image_processor.py` | Clamps and validates bounding boxes, preserves original crops, applies configurable preprocessing (resize, grayscale, bilateral denoise, CLAHE, optional adaptive threshold), and saves local evidence crops in `detected_plates/`. |
| `ocr.py` | Initializes and caches a single `easyocr.Reader`, sorts multi-line plate detections in reading order, extracts raw and normalized text with weighted confidence, and falls back to the original crop when preprocessing underperforms. |
| `event_processor.py` | Resolves `ENTRY` or `EXIT` from configured camera roles (`ENTRY_GATE_1`, `EXIT_GATE_1`), suppresses repeated readings within `duplicate_cooldown_seconds`, and routes uncertain or invalid-format readings to `pending` manual review. |
| `video_processor.py` | Orchestrates image, MP4 video, and optional webcam streams using `cv2.VideoCapture` with configurable `frame_skip`, FPS measurement, stationary bounding-box OCR reuse, and guaranteed resource cleanup. |
| `main.py` | CLI runner for headless batch processing of an image or MP4 video. |
| `dashboard.py` & `app.py` | Multi-page Streamlit web dashboard (Overview, Live/Video Monitor, Vehicle Search, Event History, Manual Review Queue, System Settings). |

---

## 4. Privacy & Security Design

- **Local-only processing:** Images, videos, evidence crops, logs, and SQLite records remain on the local machine; no vehicle records are sent to external APIs.
- **No automatic live CCTV connection:** Institutional IP camera integration is disabled by default (`ENABLE_IP_CAMERA=false`).
- **Human-in-the-loop safeguard:** Low-confidence or format-invalid readings enter the `pending` review queue rather than being silently confirmed.
- **Retention control:** `cleanup_old_evidence()` removes locally stored crops older than `evidence_retention_days`.
