# Smart University Vehicle Number Plate Recognition and Entry/Exit Monitoring System

An AI-powered prototype using **Ultralytics YOLO**, **OpenCV**, **EasyOCR**, **SQLite**, and **Streamlit** to detect vehicle license plates from images, recorded MP4 videos, or an optional webcam, extract registration numbers, distinguish gate `ENTRY` and `EXIT` events, suppress duplicate frame detections, flag uncertain readings for human review, and store searchable history locally.

> **Important Scope & Model Notice:**
> - This prototype uses a **plate-specific** YOLO model (`models/license_plate_detector.pt`), not a general vehicle detector. Model weights are not bundled in the repository and must be downloaded per [`models/README.md`](models/README.md).
> - Live university CCTV/IP camera integration is **disabled by default** (`ENABLE_IP_CAMERA=false`) until formal institutional authorization is obtained.

---

## Dashboard preview

![Campus Gate overview with fictional traffic data](assets/dashboard_assets/overview.png)

[Mobile overview](assets/dashboard_assets/mobile.png) · [Sign-in screen](assets/dashboard_assets/login.png)

Screenshots use fictional records in an isolated test instance. Model weights are deliberately absent in the layout test.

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
- **Eight-Page Streamlit Dashboard:**
  1. **Overview Dashboard** (real-time SQLite KPIs, entry/exit charts, daily activity, source status)
  2. **Live / Video Monitor** (upload/sample/webcam, frame skip, bounding boxes, FPS, live event status)
  3. **Campus Analytics** (estimated occupancy, overnight visits, hourly traffic and daily or weekly reports)
  4. **Vehicle Search** (normalized lookup, first/last seen, unresolved entry detection)
  5. **Vehicle Event History** (date/plate/type/camera/status filters + CSV export)
  6. **Manual Review Queue** (evidence image inspection, confirm, correct & audit, or reject)
  7. **System Settings** (administrator only)
  8. **Administration** (operator management and vehicle database snapshots)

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
├── visits.py                  # Confirmed visit pairing and aggregate reports
├── dashboard.py               # 8-page Streamlit UI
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
│   ├── test_dashboard.py
│   ├── test_stability.py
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
python access.py  # first setup only, choose a private administrator passphrase
python -m streamlit run app.py
```

**Linux / macOS:**
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python access.py  # first setup only, choose a private administrator passphrase
python -m streamlit run app.py
```

---

### Dashboard accounts and recovery

Run setup in a private interactive terminal from the project directory. Choose 15–256 characters for the passphrase and keep it in a password manager. There is no default login. The first account is the administrator. The local dashboard binds to 127.0.0.1. Use **Administration** to create or disable named operators. Disabling invalidates previous sessions, including after reactivation. Five consecutive failed sign-ins trigger a one-minute wait.

Operators can monitor, search, review and download aggregate analytics. Settings, the explicit bulk history CSV, account management and database copies require administrator access. Operators can still copy visible data. Review decisions record the username. Sessions expire after 15 minutes without a full dashboard interaction or eight hours total. Automatic polling does not extend a session. Sign out before leaving a shared machine.

Use **Create verified backup** for a vehicle database snapshot and **Restore to a separate database** for recovery. Stop all writers, set DATABASE_PATH in .env to the displayed recovered file, then restart. The previous file remains untouched. Snapshots exclude accounts, settings and evidence images. Protect these files and the backups separately with OS permissions and encrypted storage. The CLI and direct filesystem access are outside dashboard authentication.

Retention checks run when processing starts and approximately hourly while a signed-in dashboard is active. Run `python maintenance.py` for a standalone sweep. Only app-pattern JPEG files older than the configured age are eligible. Zero disables deletion. Database events, logs and backups require separate retention decisions.

## 7. Demonstration Workflow (For Beginners)

1. Ensure `models/license_plate_detector.pt` is placed in `models/` (see [`models/README.md`](models/README.md)).
2. Run `python access.py` once, then launch `python -m streamlit run app.py` and sign in.
3. Open **Live / Video Monitor**, choose **Upload Video** (or **Sample Video**), and select `ENTRY_GATE_1` (`ENTRY`).
4. Click **Start Processing** to view YOLO plate bounding boxes, cropped plate previews, EasyOCR text, confidence scores, and saved SQLite status.
5. Open **Overview Dashboard** to verify live KPI metrics and charts update from SQLite.
6. Open **Vehicle Search** and enter the recognized plate to view its timeline and unresolved-entry status.
7. Open **Manual Review Queue** to confirm, correct, or reject any low-confidence readings.
8. Process an exit video using `EXIT_GATE_1` (`EXIT`), then inspect **Vehicle Event History** and export filtered CSV records.

---

### Reading the results

Traffic totals, unique plates, open entries and visit durations use confirmed events. The review queue keeps uncertain readings separate. An open entry means there is no subsequent confirmed exit in the records. It cannot establish a vehicle’s current location.

Video processing associates boxes using position, size and recent motion. A track votes on up to five fresh reads. Automatic confirmation requires a strict majority and at least two matching readings that independently pass validation. Review notes show the competing readings and counts. Indian mode routes unfamiliar regional prefixes to review using a conservative local list. This does not verify registrations.

The English reader can omit non-Latin characters. Generic validation changes format checks only. For unfamiliar footage select **Require manual review for every reading** in the monitor or use `--review-only` with the CLI. This applies to the run and leaves previous events untouched.

After saving, periodic OCR checks look for a changed plate. Tracks can split or merge when traffic overlaps. Stopping early discards unfinished votes. Evidence is written only after duplicate checks.

Select **Use recording start time** for archived footage or pass an ISO date and time to the CLI.

```powershell
python main.py --source data/sample_videos/entry_gate.mp4 --camera ENTRY_GATE_1 --frame-skip 5 --recording-start 2026-01-01T08:00:00+05:30
```

Frame offsets are estimated using the video frame rate. Without a start time or usable frame rate, events use processing time. Review notes retain the source frame and available offset. By default the assigned gate role determines direction.

### Campus Analytics

Select **Daily** or **Weekly** and a through date. Weekly reports cover seven local calendar days ending on that date. Today's report stops at the current time. Open visits include confirmed entries before the reporting period that have no subsequent confirmed exit by the cutoff. A missed exit or imported recording can skew this estimate.

Repeated entries restart a stay. Unmatched exits and repeated entries appear under **Pairing issues**. Visits and mean durations are grouped by exit date. Overnight means crossing local midnight. Peak hours combine entries and exits across the selected dates. CSV summaries contain daily totals without vehicle identifiers.

### Shared gates and crossing lines

For a stationary camera, enable **Count line crossings only** in the monitor. Choose the direction into campus and set the line position as a percentage from the top (up/down) or left (left/right). The preview shows the line and temporary track numbers. Choose a location where plates remain visible on both sides. Try 1280 pixels for distant plates and reduce frame skipping for faster movement.

```powershell
python main.py --source data/sample_videos/gate.mp4 --camera ENTRY_GATE_1 --entry-direction down --line-percent 75 --frame-skip 5 --review-only
```

The opposite direction records an exit even for a camera normally assigned to entry. A plate center must move across the line and clear a 1.5% margin on each side. Only the first crossing per continuous track is eligible, subject to duplicate checks. The event time comes from the first sampled frame beyond the margin. Evidence may come from a better frame among the last five readings. Notes link the crossing and evidence frames.

Track numbers restart for each stream. The tracker matches visible plates by size, overlap and predicted movement. It can lose identity after occlusion or a jump in camera position. A missed plate means a missed crossing. This mode cannot count vehicles whose plates are hidden.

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

### Reproducing the accuracy and stability checks

For the Windows Python 3.11 dependency snapshot, see the [installation guide](docs/installation.md). To test a checkout without private data, weights or AI packages, follow the [CI and WebSocket checks](docs/testing.md#running-the-ci-checks-without-model-weights).

Run `python evaluate.py --synthetic` with local weights for a small diagnostic. See [evaluation and replay instructions](docs/testing.md#6-reproducible-image-evaluation) for private labelled datasets, metric definitions and repeated-video tests. Run `python evaluate.py --challenge` for a second synthetic set. The manual review queue can display a separate digit re-read for a malformed Indian district field, or format-based hints when no second reading is available. Always verify a correction against the original crop.
