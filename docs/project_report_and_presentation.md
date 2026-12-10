# Project Report & Presentation Content
## Smart University Vehicle Number Plate Recognition and Entry/Exit Monitoring System Using YOLO, OpenCV, OCR, and SQLite

---

# PART A: COLLEGE MINI-PROJECT REPORT MATERIAL

## 1. Abstract
Manual logging of vehicles entering and exiting a university campus is time-consuming, error-prone, and difficult to audit or search later. This project presents a modular computer-vision and database prototype—**Smart University Vehicle Number Plate Recognition and Entry/Exit Monitoring System**—built using Python 3.11, Ultralytics YOLO, OpenCV, EasyOCR, SQLite, and Streamlit. The system processes authorized vehicle images, recorded MP4 videos, or optional webcam streams, localizes license plates via a plate-specific YOLO detector, crops and preprocesses plate regions with OpenCV, extracts registration text using EasyOCR, validates format and confidence thresholds, suppresses repeated frame observations via a cooldown mechanism, maps gate sources (`ENTRY_GATE_1`, `EXIT_GATE_1`) to `ENTRY` and `EXIT` events, and stores timestamped records in SQLite for live visualization, search, manual review, and CSV export.

## 2. Introduction
Campus security gates handle continuous inflows and outflows of student, staff, and visitor vehicles. Maintaining paper registers makes historical lookups slow and inconsistent. Automatic Number Plate Recognition (ANPR) combines object detection and Optical Character Recognition (OCR) to digitize gate monitoring while retaining human oversight for uncertain readings and adhering to institutional privacy safeguards.

## 3. Problem Statement
Manual recording of registration numbers and timestamps at university gates suffers from:
- Slow manual data entry during peak hours.
- Inconsistent formatting (lowercase, spacing, illegible handwriting).
- Difficult historical search and lack of automated entry/exit summaries.
- No structured workflow to audit or correct uncertain entries.

## 4. Project Objectives
1. Detect license plate regions in images and recorded video frames using a plate-specific YOLO model.
2. Crop and preprocess plate regions using OpenCV while retaining original crops.
3. Extract registration text and confidence scores using EasyOCR.
4. Normalize text, validate plausible plate formats, and route low-confidence readings to a manual review queue.
5. Distinguish `ENTRY` and `EXIT` events using explicitly configured gate source roles.
6. Suppress duplicate event records caused by adjacent video frames.
7. Store vehicles, events, and review audits in a local SQLite database.
8. Provide a professional, searchable Streamlit dashboard with CSV export.

## 5. Existing System
Traditional university gate monitoring relies on handwritten security logbooks or basic spreadsheets maintained by gate personnel. Searching for a specific vehicle's prior visits requires flipping through pages or scanning unstructured entries, and there is no photographic evidence crop linked to an entry.

## 6. Proposed System
The proposed software prototype automates plate detection, character recognition, duplicate suppression, and database logging in an offline-first local application:
- Supports sample images, recorded MP4 videos, and optional webcam input.
- Uses a dedicated license-plate YOLO model (`models/license_plate_detector.pt`) rather than a generic vehicle detector.
- Separates uncertain OCR readings into a **Manual Review Queue** with an audit trail (`review_audit_log`).
- Keeps real CCTV/IP camera integration disabled by default (`ENABLE_IP_CAMERA=false`) until formal institutional approval.

## 7. Hardware Requirements
- **Minimum Prototype Setup:** Laptop or desktop PC (Windows 10/11, Linux, or macOS), multi-core CPU, 8 GB RAM recommended, storage for sample videos and evidence crops, webcam (optional).
- **Recommended Acceleration:** NVIDIA CUDA-capable GPU (automatically detected by PyTorch/Ultralytics when present, not required).

## 8. Software Requirements
- Python 3.11
- Ultralytics (`ultralytics>=8.3.0`)
- OpenCV (`opencv-python>=4.9.0.80`)
- EasyOCR (`easyocr>=1.7.1`)
- Streamlit (`streamlit>=1.38.0`)
- Pandas (`pandas>=2.2.0`), Pillow (`pillow>=10.3.0`), NumPy (`numpy>=2.0.0,<3.0.0`)
- Pytest (`pytest>=8.2.0`)
- SQLite (Python standard library `sqlite3`)

## 9. System Architecture
See [`architecture.md`](architecture.md) for the full layered block diagram and module responsibilities (`config.py`, `utils.py`, `database.py`, `detector.py`, `image_processor.py`, `ocr.py`, `event_processor.py`, `video_processor.py`, `main.py`, `dashboard.py`, `app.py`).

## 10. Workflow
See [`workflow.md`](workflow.md) for the step-by-step pipeline from frame capture through YOLO detection, OpenCV preprocessing, EasyOCR extraction, confidence/format validation, gate role mapping, cooldown deduplication, SQLite storage, and manual operator review.

## 11. Module Descriptions
- **Video & Image Input (`video_processor.py`, `main.py`):** Validates JPG/JPEG/PNG/MP4 extensions, handles corrupted/missing files cleanly, manages frame skipping, and guarantees `VideoCapture` cleanup.
- **YOLO Plate Detection (`detector.py`):** Loads `models/license_plate_detector.pt`, extracts bounding boxes and confidences, draws annotated boxes, and raises `ModelNotFoundError` when weights are absent.
- **Image Cropping & Preprocessing (`image_processor.py`):** Validates bounding boxes, preserves original crops, applies resize/grayscale/denoise/CLAHE/optional thresholding, and saves evidence images locally.
- **OCR Recognition (`ocr.py`):** Caches one `easyocr.Reader`, sorts multi-line detections in reading order, extracts raw + normalized text + confidence, and compares against the original crop when needed.
- **Validation & Event Processing (`utils.py`, `event_processor.py`):** Validates Indian/generic formats, checks YOLO/OCR thresholds, flags ambiguous characters (`O/0`, `I/1`, `B/8`, `S/5`), enforces gate roles, and applies cooldown deduplication.
- **Database (`database.py`):** Manages `vehicles`, `vehicle_events`, and `review_audit_log` tables with parameterized SQL, indexes, statistics queries, and CSV export.
- **Dashboard (`dashboard.py`, `app.py`):** Six-page Streamlit UI for Overview, Live/Video Monitor, Vehicle Search, Event History, Manual Review Queue, and System Settings.

## 12. Database Design
See [`database_design.md`](database_design.md) for table schemas (`vehicles`, `vehicle_events`, `review_audit_log`), indexes, foreign keys, and example rows.

## 13. Implementation
All modules were implemented independently in Python 3.11 inside `VechileMonitoring/`, verified unit-by-unit, and integrated into both the CLI (`main.py`) and Streamlit dashboard (`app.py`).

## 14. Screenshots
*(Capture screenshots locally after running `streamlit run app.py` and obtaining `models/license_plate_detector.pt` + authorized sample footage:)*
1. Overview Dashboard KPI cards and charts
2. Live / Video Monitor showing YOLO bounding box, cropped plate, and OCR output
3. Vehicle Search timeline and unresolved-entry badge
4. Vehicle Event History with filters and CSV download button
5. Manual Review Queue showing evidence crop and operator confirm/correct/reject controls
6. System Settings configuration panel

## 15. Testing
See [`testing.md`](testing.md). All **26 automated pytest test cases** (covering SQLite operations, normalization & validation, mocked EasyOCR, event deduplication, OpenCV synthetic MP4 pipeline, missing-model error handling, and all 6 Streamlit dashboard pages via `AppTest`) passed on Python 3.11.18.

## 16. Results
- The complete modular software application, SQLite database layer, automated test suite (26/26 passing), and 6-page Streamlit dashboard are implemented and verified.
- Live end-to-end YOLO plate inference on real vehicle footage remains **pending installation of `models/license_plate_detector.pt` and authorized sample vehicle videos/images**.

## 17. Limitations
- Recognition accuracy depends heavily on lighting, glare, motion blur, camera angle, and plate wear.
- OCR engines can confuse visually similar characters (`O`/`0`, `I`/`1`, `B`/`8`, `S`/`5`), requiring human review on low-confidence readings.
- A single camera without directional tracking cannot automatically distinguish entry from exit; explicit gate camera roles (`ENTRY_GATE_1`, `EXIT_GATE_1`) are required.
- CPU-only execution runs at lower FPS than CUDA GPU inference.

## 18. Future Enhancements
- Real-time multi-object tracking (e.g., ByteTrack/SORT) and line-crossing direction verification.
- Integration with authorized university IP/RTSP cameras behind role-based authentication.
- Automated daily/weekly PDF/email summary reports for campus security.
- Fine-tuning the plate YOLO detector on local university campus lighting and regional plate styles.

## 19. Conclusion
The prototype successfully demonstrates an end-to-end, modular ANPR and campus gate monitoring architecture combining computer vision, OCR, duplicate suppression, relational database logging, human-in-the-loop review, and responsible privacy safeguards.

## 20. References
1. Ultralytics YOLO Documentation — `https://docs.ultralytics.com/`
2. OpenCV Documentation — `https://docs.opencv.org/`
3. EasyOCR GitHub Project — `https://github.com/JaidedAI/EasyOCR`
4. Streamlit Documentation — `https://docs.streamlit.io/`
5. SQLite Documentation — `https://www.sqlite.org/docs.html`
6. Python 3.11 Documentation — `https://docs.python.org/3/`
7. Koushim YOLOv8 License Plate Detection Model (MIT) — `https://huggingface.co/Koushim/yolov8-license-plate-detection`

---

# PART B: PRESENTATION SLIDE OUTLINE

### Slide 1: Title
- **Smart University Vehicle Number Plate Recognition and Entry/Exit Monitoring System**
- Using YOLO, OpenCV, EasyOCR, SQLite, and Streamlit

### Slide 2: Problem Statement
- Manual gate registers are slow, error-prone, and hard to search
- No structured audit trail or automated entry/exit summaries
- Need for a local, verifiable prototype before institutional CCTV deployment

### Slide 3: Project Objectives
- Detect number plates with a plate-specific YOLO model
- Extract & normalize registration text via OpenCV + EasyOCR
- Validate readings and queue uncertain cases for manual review
- Map gate roles (`ENTRY`/`EXIT`), suppress duplicate frames, and store in SQLite

### Slide 4: Technology Stack
- **Python 3.11** | **Ultralytics YOLO** | **OpenCV** | **EasyOCR**
- **SQLite** | **Streamlit** | **Pandas & Pillow** | **Pytest**

### Slide 5: System Architecture
- Video/Image Input -> OpenCV Frame Capture -> Plate-Specific YOLO -> Crop & Preprocess -> EasyOCR -> Validation & Confidence Gate -> Role Mapping & Cooldown Deduplication -> SQLite -> Streamlit Dashboard

### Slide 6: Workflow & Safeguards
- Configurable thresholds (`YOLO >= 0.40`, `OCR >= 0.60`)
- Cooldown duplicate suppression (`60s` default)
- Human-in-the-loop review queue + `review_audit_log`
- Live CCTV disabled by default; institutional authorization required

### Slide 7: Database Design (SQLite)
- `vehicles` (unique normalized plates)
- `vehicle_events` (timestamped ENTRY/EXIT, confidences, camera ID, review status, evidence path)
- `review_audit_log` (auditable operator corrections and status transitions)

### Slide 8: Streamlit Dashboard (6 Pages)
- Overview Dashboard (KPIs & charts)
- Live / Video Monitor (image, MP4, sample video, optional webcam)
- Vehicle Search (timeline & unresolved entry check)
- Vehicle Event History (multi-filter table + CSV export)
- Manual Review Queue (confirm, correct, reject)
- System Settings (thresholds, preprocessing, gate roles, retention)

### Slide 9: Implementation & Verification Results
- Modular 10-file Python codebase implemented and tested
- **26 / 26** automated `pytest` tests passing (including Streamlit `AppTest` across all 6 pages)
- Missing-model guard verified; real-footage accuracy metrics pending model download (`models/license_plate_detector.pt`)

### Slide 10: Future Scope & Conclusion
- Multi-frame tracking & directional line-crossing
- Role-based authentication & authorized IP camera integration
- Campus-specific fine-tuning on diverse lighting/angles
