# Smart University Vehicle Number Plate Recognition and Entry/Exit Monitoring System

An AI-powered prototype using **Ultralytics YOLO**, **OpenCV**, **EasyOCR**, **SQLite**, and **Streamlit** to detect vehicle license plates from images, recorded MP4 videos, or an optional webcam, extract registration numbers, distinguish gate `ENTRY` and `EXIT` events, suppress duplicate frame detections, flag uncertain readings for human review, and store searchable history locally.

> **Important Scope & Model Notice:**
> - This prototype uses a **plate-specific** YOLO model (`models/license_plate_detector.pt`), not a general vehicle detector. Model weights are not bundled in the repository and must be downloaded per [`models/README.md`](models/README.md).
> - Live university CCTV/IP camera integration is **disabled by default** (`ENABLE_IP_CAMERA=false`) until formal institutional authorization is obtained.

---

## 1. Objectives

1. Detect vehicle license plate regions in images and video frames using a plate-trained YOLO model.
2. Crop and preprocess detected plate regions with OpenCV while preserving original evidence crops.
3. Recognize registration text and confidence scores using EasyOCR.
4. Normalize and validate candidate registration strings, routing uncertain readings into a manual-review queue.
5. Distinguish `ENTRY` and `EXIT` events using explicitly configured gate source roles (`ENTRY_GATE_1`, `EXIT_GATE_1`).
6. Suppress repeated frame observations using a configurable cooldown window.
7. Persist vehicle identities, timestamped events, and review audits in a local SQLite database.
8. Provide a professional Streamlit monitoring dashboard with search, filtering, manual review, and CSV export.

---

## 2. Key Features

- **Offline Image & MP4 Video Processing:** Upload JPG/JPEG/PNG images, upload MP4 videos, pick from `data/sample_videos/`, or use an optional webcam.
- **Plate-Specific YOLO Detection:** Configurable confidence threshold, automatic CPU/GPU selection, multi-vehicle support, and clear error reporting when weights are missing.
- **Dual-Crop EasyOCR Engine:** Cached EasyOCR reader, multi-line plate reading order sorting, raw + normalized text retention, and fallback comparison against the un-preprocessed crop.
- **Format & Confidence Gating:** Indian state/BH and generic alphanumeric format modes, configurable YOLO/OCR thresholds, ambiguous character flagging (`O/0`, `I/1`, `B/8`, `S/5`), and human-in-the-loop review.
- **Gate Role Mapping & Deduplication:** Explicit `ENTRY` / `EXIT` source roles and cooldown-based duplicate suppression across memory and SQLite.
- **Six-Page Streamlit Dashboard:**
  1. **Overview Dashboard** (real-time SQLite KPIs, entry/exit charts, daily activity, source status)
  2. **Live / Video Monitor** (upload/sample/webcam, frame skip, bounding boxes, FPS, live event status)
  3. **Vehicle Search** (normalized lookup, first/last seen, unresolved entry detection)
  4. **Vehicle Event History** (date/plate/type/camera/status filters + CSV export)
  5. **Manual Review Queue** (evidence image inspection, confirm, correct & audit, or reject)
  6. **System Settings** (thresholds, preprocessing toggles, camera roles, evidence retention)

---

## 3. Technology Stack

| Technology | Role |
|---|---|
| Python 3.11 | Core programming language |
| Ultralytics YOLO | License plate region detection |
| OpenCV | Image/video decoding, cropping, preprocessing, bounding-box overlays |
| EasyOCR | Alphanumeric registration text recognition |
| SQLite | Local relational database (`vehicles`, `vehicle_events`, `review_audit_log`) |
| Streamlit | Multi-page campus monitoring web dashboard |
| Pandas | Filtering, tabular display, and CSV export |
| Pillow | Image preview handling |
| Pytest | Automated unit and integration testing |
| Python `logging` | Rotating file logging (`logs/application.log`) |

---

## 4. System Architecture

```text
Image / MP4 Video / Optional Webcam
        │
        ▼
OpenCV Frame Capture (video_processor.py)
        │
        ▼
Plate-Specific YOLO Detection (detector.py)
        │
        ▼
Crop & Preprocess + Preserve Original (image_processor.py)
        │
        ▼
EasyOCR Text & Confidence Extraction (ocr.py)
        │
        ▼
Normalization, Validation & Confidence Checks (utils.py)
        │
        ▼
Gate Role Mapping & Cooldown Deduplication (event_processor.py)
        │
        ▼
SQLite Storage & Audit Trail (database.py)
        │
        ▼
Streamlit Monitoring Dashboard (dashboard.py / app.py)
```

---

## 5. Folder Structure

```text
VechileMonitoring/
├── app.py                     # Streamlit entry point
├── main.py                    # CLI batch processor for images/MP4 videos
├── config.py                  # Centralized paths, .env loading, and RuntimeSettings
├── utils.py                   # Logging, normalization, validation, evidence retention
├── database.py                # SQLite schema, CRUD, analytics, audit log, CSV export
├── detector.py                # Plate-specific YOLO loader, inference, bounding-box drawing
├── image_processor.py         # Bbox validation, cropping, preprocessing, evidence saving
├── ocr.py                     # Cached EasyOCR reader, multi-line sorting, fallback compare
├── event_processor.py         # ENTRY/EXIT source role resolution & cooldown deduplication
├── video_processor.py         # End-to-end OpenCV frame/video pipeline
├── dashboard.py               # 6-page Streamlit UI
├── requirements.txt           # Compatible Python dependencies
├── .env.example               # Example environment configuration
├── .gitignore
├── models/
│   └── README.md              # Plate-specific YOLO download & license instructions
├── data/
│   ├── sample_videos/         # Place authorized sample MP4 files here
│   ├── test_images/           # Place authorized test JPG/PNG images here
│   └── processed/
├── detected_plates/           # Saved evidence crops (retention-managed)
├── database/
│   └── vehicle_records.db     # Auto-created SQLite database
├── logs/
│   └── application.log        # Rotating application log
├── tests/
│   ├── test_database.py
│   ├── test_validation.py
│   ├── test_ocr.py
│   ├── test_event_processor.py
│   └── test_pipeline.py
├── docs/
│   ├── architecture.md
│   ├── workflow.md
│   ├── database_design.md
│   ├── testing.md
│   ├── installation.md
│   └── project_report_and_presentation.md
└── assets/
    └── dashboard_assets/
```

---

## 6. Quick Start (Windows Primary)

### Prerequisites
- **Python 3.11** (recommended for PyTorch / Ultralytics / EasyOCR compatibility)
- Internet connection for initial package and model downloads

### Installation & Startup

**Windows (PowerShell / CMD):**
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download a plate-specific YOLO model into `models/license_plate_detector.pt` by following [`models/README.md`](models/README.md).

Then start the dashboard:
```powershell
streamlit run app.py
```

**Linux / macOS:**
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 7. Demonstration Workflow (For Beginners)

1. Ensure `models/license_plate_detector.pt` is placed in `models/` (see [`models/README.md`](models/README.md)).
2. Start the app with `streamlit run app.py`.
3. Open **Live / Video Monitor**, choose **Upload Video** (or **Sample Video**), and select `ENTRY_GATE_1` (`ENTRY`).
4. Click **Start Processing** to view YOLO plate bounding boxes, cropped plate previews, EasyOCR text, confidence scores, and saved SQLite status.
5. Open **Overview Dashboard** to verify live KPI metrics and charts update from SQLite.
6. Open **Vehicle Search** and enter the recognized plate to view its timeline and unresolved-entry status.
7. Open **Manual Review Queue** to confirm, correct, or reject any low-confidence readings.
8. Process an exit video using `EXIT_GATE_1` (`EXIT`), then inspect **Vehicle Event History** and export filtered CSV records.

---

## 8. Running Automated Tests

```powershell
pytest -v
```

See [`docs/testing.md`](docs/testing.md) for test coverage and exact observed results.

---

## 9. Common Errors & Solutions

- **`ModelNotFoundError`:** Download a license-plate YOLO model per [`models/README.md`](models/README.md) and place it at `models/license_plate_detector.pt`.
- **Webcam cannot open:** Close other apps using the camera or switch to **Upload Video** / **Upload Image** mode.
- **First EasyOCR run hangs briefly:** EasyOCR downloads its English recognition model (~100 MB) once and caches it locally.

---

## 10. Privacy & Known Limitations

- **Privacy:** All data stays local by default. Connecting live university CCTV cameras requires written institutional authorization, access restrictions, and a defined data retention policy (`EVIDENCE_RETENTION_DAYS`). Never rely solely on automated OCR for disciplinary or security access decisions.
- **Limitations:** Recognition accuracy depends on lighting, motion blur, camera angle, plate condition, and the chosen plate-detection weights. A single camera cannot automatically determine vehicle direction without explicit gate configuration or a validated tracking method.
