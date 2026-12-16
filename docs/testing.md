# Testing & Evaluation Documentation

## 1. Test Methodology

Automated tests are written with `pytest` inside `tests/`. External vision/OCR model weights and physical cameras are mocked where required so the test suite runs deterministically on any workstation without a live CCTV feed or GPU.

To run the full test suite:

```powershell
pytest -v
```

---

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
  - **53 / 53 tests passed** in Python 3.11.18 (`tests/test_database.py`, `tests/test_validation.py`, `tests/test_ocr.py`, `tests/test_event_processor.py`, `tests/test_pipeline.py`, `tests/test_dashboard.py`, `tests/test_stability.py`).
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

## 6. Field evaluation still required

Because `models/license_plate_detector.pt` and real campus vehicle footage are external dependencies not bundled in the repository, **no real-world accuracy, precision, recall, or FPS benchmarks are fabricated here**.

Once you place a plate-specific `.pt` model in `models/license_plate_detector.pt` and run against a labelled set of authorized test images/videos, record your actual measurements for:

- **Plate Detection Precision & Recall**
- **Exact Full-Plate OCR Accuracy**
- **Average Processing Speed (FPS / ms per frame)**
- **Duplicate-Event Rate**
- **Manual Review Rate**
