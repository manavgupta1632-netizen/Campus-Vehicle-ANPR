# Testing & Evaluation Documentation

## 1. Test Methodology

Automated tests are written with `pytest` inside `tests/`. External vision/OCR model weights and physical cameras are mocked where required so the test suite runs deterministically on any workstation without a live CCTV feed or GPU.

To run the full test suite:

```powershell
pytest -v
```

---

### Running the CI checks without model weights

In a separate Python 3.11 environment, run these commands from the repository root.

```powershell
python -m pip install -r requirements-ci.txt
python -m pip check
python -m pytest -q --tb=short
python scripts/smoke_dashboard.py
```

The test environment uses headless OpenCV and mock readers. Install the full application dependencies separately for real inference. The workflow in `.github/workflows/tests.yml` runs on Windows and Ubuntu for pushes to main, pull requests and manual dispatch. It has read-only repository access and does not need account credentials, weights or sample videos.

The smoke test copies Python sources and the dashboard theme into a temporary directory. It checks HTTP health and HTML, connects two independent Streamlit WebSocket sessions, verifies the administrator setup screen and opens another connection after closing both. It stops its own server on completion. This checks startup and connection handling, not browser layout, upload throughput or session recovery during inference. The protocol check uses the Streamlit version pinned in the CI requirements.

## 2. Automated Test Cases

| Test File | Test Function | Verified Behaviour |
|---|---|---|
| `tests/test_database.py` | `test_initialize_database_creates_tables` | Creates `vehicles`, `vehicle_events`, and `review_audit_log` tables. |
| `tests/test_database.py` | `test_add_vehicle_handles_duplicates_safely` | Normalizes plates and ignores duplicate primary keys cleanly. |
| `tests/test_database.py` | `test_save_and_retrieve_vehicle_events` | Saves timestamped `ENTRY` events and queries them via `get_all_events()`. |
| `tests/test_database.py` | `test_search_vehicle_and_history` | Handles missing plates, normalizes queries, and marks entry without exit as unresolved. |
| `tests/test_database.py` | `test_update_review_status_and_correct_plate_with_audit` | Corrects uncertain plates, updates `review_status`, and records before/after audit rows. |
| `tests/test_database.py` | `test_statistics_export_and_delete` | Computes real summary stats, exports CSV, and deletes events safely. |
| `tests/test_validation.py` | `test_lowercase_and_whitespace_normalization` | Converts to uppercase and removes spaces, hyphens, and punctuation. |
| `tests/test_validation.py` | `test_indian_and_generic_plate_validation` | Validates Indian state, BH-series, and generic alphanumeric formats; rejects empty/digits-only strings. |
| `tests/test_validation.py` | `test_invalid_characters_and_short_text` | Flags short or malformed strings for review. |
| `tests/test_validation.py` | `test_confidence_thresholds_flag_manual_review` | Routes low YOLO or low OCR confidence observations to manual review. |
| `tests/test_validation.py` | `test_ambiguous_characters_flagged_without_mutation` | Flags `O/0`, `I/1`, `B/8`, `S/5` without silently mutating OCR text. |
| `tests/test_ocr.py` | `test_empty_crop_returns_empty_result` | Returns empty text and `0.0` confidence safely for empty arrays. |
| `tests/test_ocr.py` | `test_empty_ocr_output_handled_gracefully` | Handles blank EasyOCR output without crashing. |
| `tests/test_ocr.py` | `test_multiline_plate_normalization_and_confidence` | Sorts two-line plate detections top-to-bottom and computes weighted confidence. |
| `tests/test_ocr.py` | `test_original_crop_fallback_used_when_preprocessed_fails` | Falls back to `original_crop` when preprocessed crop yields empty/low confidence. |
| `tests/test_ocr.py` | `test_ocr_exception_does_not_crash` | Catches OCR runtime exceptions and returns structured error info. |
| `tests/test_event_processor.py` | `test_entry_and_exit_events` | Maps `ENTRY_GATE_1 -> ENTRY` and `EXIT_GATE_1 -> EXIT`. |
| `tests/test_event_processor.py` | `test_duplicate_suppression_within_cooldown_and_after_expiry` | Suppresses repeated observations inside cooldown while allowing distinct vehicles and post-cooldown events. |
| `tests/test_event_processor.py` | `test_uncertain_ocr_routed_to_manual_review` | Sends low-confidence / invalid-format readings to `pending` status. |
| `tests/test_event_processor.py` | `test_unconfigured_camera_raises_value_error` | Rejects unknown camera IDs with no configured role. |
| `tests/test_pipeline.py` | `test_missing_model_raises_clear_error` | Raises `ModelNotFoundError` when `models/license_plate_detector.pt` is absent. |
| `tests/test_pipeline.py` | `test_bbox_validation_and_preprocessing` | Clamps out-of-bounds boxes, rejects invalid slices, and preserves original + preprocessed crops. |
| `tests/test_pipeline.py` | `test_mocked_detector_and_draw_detections` | Extracts boxes/confidences and draws overlays on a test frame. |
| `tests/test_pipeline.py` | `test_video_pipeline_on_synthetic_mp4` | Runs OpenCV -> mocked YOLO -> preprocessing -> mocked OCR -> deduplication -> SQLite on a synthetic MP4 file. |
| `tests/test_pipeline.py` | `test_invalid_video_path_raises_video_input_error` | Raises `VideoInputError` cleanly for missing video files. |
| `tests/test_dashboard.py` | `test_all_dashboard_pages_render_without_exception` | Uses Streamlit `AppTest` with seeded SQLite data to verify all 6 dashboard pages render without runtime exceptions. |

---

## 3. Observed Test Results

- **Automated Unit, Pipeline & Dashboard Smoke Suite (`pytest -v`):**
  - **75 / 75 tests passed** in Python 3.11.18 (`tests/test_database.py`, `tests/test_validation.py`, `tests/test_ocr.py`, `tests/test_event_processor.py`, `tests/test_pipeline.py`, `tests/test_dashboard.py`, `tests/test_stability.py`, `tests/test_visits.py`, `tests/test_access.py`).
- **Live HTTP Health Probe (`streamlit run app.py`):**
  - Verified `/_stcore/health` returned HTTP `200 ok`.
- **Missing-Model & Missing-Input CLI Guard (`main.py`):**
  - Verified clean error reporting without unhandled stack traces.

---

## 4. Video evaluation

The regression suite also covers cancellation, resource sharing, invalid uploads, capture release, temporary file cleanup, moving plate votes, duplicate evidence, replay order, navigation and pending exits.

On a local CPU run with one 788-frame recording at 30 FPS, sampling every fifth frame analyzed 158 frames. Before the stricter confirmation checks, the CLI processed 8.00 sampled frames/s. Streamlit AppTest processed 8.04 sampled frames/s. Both saved 15 readings, with 13 pending review. Tests used separate SQLite files with evidence saving disabled. The recording and database remain private.

After adding the prefix check and independent frame confidence requirement, the CLI processed the same clip in 19.85 seconds (7.96 sampled frames/s). All 15 records went to review under Indian validation without forcing review-only mode. The footage includes Chinese plates outside the English reader’s supported script. The result measures routing, not OCR accuracy.

The clip has no verified passage labels. These results measure throughput and review workload. They cannot establish precision, recall, or whether the tracker missed vehicles. Check direction, overlapping vehicles, short passages and incorrect confirmations on labelled footage before deployment.

## 5. Crossing checks

The controlled tests exercise all four entry directions, reversal, line jitter, a stationary plate, and the monitor toggle. For a real test, keep the camera fixed, use review-only mode and compare the marked tracks with hand-labelled passages in each direction. Check that fixed camera roles do not override movement. Use separate test databases to avoid cooldown effects across trials.

Two local recordings were tested in isolated databases with review-only mode, every fifth frame, and downward entry across a line at 75% of image height. The dense traffic clip yielded one pending crossing at 2.33 seconds (91 analyzed frames, detector size 1280). The divided road clip yielded two at 2 and 3 seconds (80 analyzed frames, size 640). Direction was assigned for testing. These clips have no verified gate labels or passage totals.

## 6. Reproducible image evaluation

Run from the project root with the virtual environment active and the local model files installed.

```powershell
python evaluate.py --synthetic
python evaluate.py --challenge
python evaluate.py --manifest data/test_images/labels.json
```

Use a private manifest of independently labelled images. The example below illustrates the format with fictional values. Paths are relative to the manifest. Each box is left, top, right, bottom in original pixels. Include every visible plate and use an empty list for verified negatives.

```json
[
  {"image": "gate.jpg", "plates": [{"box": [40, 50, 210, 100], "text": "OD02AB1234"}]},
  {"image": "empty.jpg", "plates": []}
]
```

The evaluator runs the configured detector and English OCR with a temporary database, cooldown off and evidence saving disabled. Predictions in descending detector confidence order match the best unused reference at intersection over union of at least 0.50. Unmatched predictions count as false positives. Exact OCR compares uppercase alphanumeric text against matched references. End-to-end accuracy includes missed plates. Undefined rates are null. Duplicate boxes measure overlap within a still image, not duplicate vehicle events.

Use independent Latin-script labels from authorized images for field metrics. Keep whole vehicles and adjacent frames together when separating development and evaluation sets. Include distant vehicles, motorcycles, glare, low light and negatives. Record the model, settings and dataset version. For video, separately annotate true crossing times, directions and passage counts. Review-only is useful for unfamiliar footage.

### Synthetic baseline

Four fictional plate strings at three size/brightness combinations and one blank control exercise the real models. These rendered images share a single font and simple backgrounds. They cannot estimate field performance. Review hints remain optional, do not modify OCR text and do not contribute to exact matches.

On the local CPU configuration, 12 of 12 boxes matched and there were no extra boxes (precision, recall and F1 each 1.00). Only 3 of 12 full readings matched the labels (25%). Nine were routed to review. There were no false confirmations in this small set. Repeating letters and digits such as O/0, Z/2 and S/5 caused high-confidence errors. The same results were observed in a second run.

## 7. Repeated video processing

```powershell
python soak_test.py data/sample_videos/first.mp4 data/sample_videos/second.mp4 --minutes 15 --skip 30 --report data/processed/replay.csv
```

Choose a new report filename for each run. This command cycles through complete clips until their cumulative source time reaches the requested minutes. It reuses the models and creates a temporary records database per pass. It disables evidence saving and retention. The first seconds column is cumulative source time. Elapsed time is per pass and excludes model loading. Peak RSS is the highest process memory sample after a processed frame, not an OS high-water mark. End RSS is sampled after capture release. The frame check compares the analyzed count with the count expected from the video metadata.

For tracking accuracy, use a much smaller skip. The default here reduces compute for resource testing and can miss movements between frames. This exercise does not cover browser reconnection, simultaneous users, webcam stability or unattended monitoring.

A local replay alternated two 30 FPS clips for 64 passes at skip 30, covering 907.733 seconds of source footage in 268.0 seconds of processing. All 960 expected samples were processed. Peak sampled RSS reached 721.8 MB. Average post-release RSS was 547.5 MB across the first ten passes and 596.0 MB across the last ten. The run used the default detector size of 640 and no browser. The first clip produced no detections at this size. The workload tested repeated capture and release, not counting accuracy or a full session timeout.

## 8. District digit review experiment

The optional second pass reads a small digit region from the original crop when an Indian-format candidate is malformed and the components separate clearly. The reader may mistake a series letter for a second digit. Suggestions are saved as unverified review notes. They never replace the observed plate, affect votes or automatically confirm an event. A reviewer must check the original crop.

| Synthetic set | Exact primary reads | Pending | Correct suggestions / suggestions made |
|---|---:|---:|---:|
| Original, 4 strings at 3 sizes | 3/12 | 9 | 8/8 |
| Challenge, 8 other strings at 2 sizes | 7/16 | 9 | 9/9 |

The challenge set uses a different OpenCV font and mild blur. Both sets were inspected during development. These are regression results on rendered plates, not independent validation. No labelled campus footage was used. One original crop lacked enough distinct components to attempt a second read.

## 9. Optional responsive browser checks

With the CI dependencies installed, add Playwright to the test environment and run from the repository root with Microsoft Edge installed.

```powershell
python -m pip install playwright==1.66.0
python scripts/check_layout.py
```

The script creates a temporary app copy, a random demo credential and fictional readings. It tests administrator sign-in and checks eight page titles, Streamlit errors and main-area horizontal overflow at 1440 × 960 and 390 × 960. Inspect the PNG files under `data/processed/layout/` for visual issues. The local pass covered all 16 page and width combinations in headless Edge. Viewport resizing does not exercise touch controls or physical devices. Video inference and model files are outside this check.
