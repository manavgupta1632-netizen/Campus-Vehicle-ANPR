# Recognition, Event Handling, and Review Workflow

## 1. Frame-by-Frame Recognition Pipeline

1. **Input Selection (`video_processor.py`):**
   - Accepts `.jpg`, `.jpeg`, `.png` images, `.mp4` recorded videos, or an optional local webcam index.
   - Unsupported extensions, missing files, corrupted streams, or unavailable cameras raise `VideoInputError` with a clear message.
   - Video streams apply configurable `frame_skip` (default `3`) to balance responsiveness and CPU load.
2. **Plate Detection (`detector.py`):**
   - Runs inference using the configured plate-specific YOLO model (`models/license_plate_detector.pt`).
   - Filters detections below `yolo_confidence` (default `0.40`).
   - If no plates are detected, the frame is displayed without creating any database event.
3. **Cropping & Preprocessing (`image_processor.py`):**
   - Validates and clamps `(x1, y1, x2, y2)` to frame dimensions.
   - Preserves `original_crop` and produces `preprocessed_crop` (upscaling small crops, grayscale conversion, bilateral denoising, CLAHE contrast enhancement, optional adaptive thresholding).
4. **OCR Extraction (`ocr.py`):**
   - Runs the cached `easyocr.Reader` on `preprocessed_crop`.
   - Sorts multi-line detections top-to-bottom, left-to-right (supporting two-line plates).
   - Retains `raw_text` and computes `normalized_text` (uppercase alphanumeric only) plus weighted `ocr_confidence`.
   - Compares against `original_crop` if the primary read is empty or below `0.50` confidence.

---

## 2. Validation and Confidence Gating

In `utils.evaluate_recognition()`:

1. **Normalization:** Converts text to uppercase and strips spaces, hyphens, and punctuation.
2. **Format Validation (`indian` or `generic`):**
   - `indian` checks standard Indian state formats (`^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$`) and BH series (`^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$`).
   - `generic` checks 4–12 alphanumeric characters containing both letters and digits.
   - **Important distinction:** Format validity does *not* prove exact vehicle identity.
3. **Confidence Checks:**
   - Compares `detection_confidence >= yolo_confidence` (default `0.40`) and `ocr_confidence >= ocr_confidence_threshold` (default `0.60`).
4. **Ambiguity Flagging:**
   - Flags `O/0`, `I/1`, `B/8`, and `S/5` as review hints without blindly rewriting characters.
5. **Routing Decision:**
   - Passes format + confidence checks -> `review_status = "confirmed"`.
   - Fails format or confidence check -> `review_status = "pending"` (sent to **Manual Review Queue**).

---

## 3. Entry / Exit Role Mapping

A single camera cannot reliably infer whether a vehicle is entering or leaving campus from a single frame alone. Therefore, `event_processor.py` resolves `event_type` strictly from the configured camera/source role:

- `ENTRY_GATE_1` -> `ENTRY`
- `EXIT_GATE_1` -> `EXIT`

Additional gate IDs can be configured safely on the **System Settings** page.

---

## 4. Duplicate Event Suppression

Vehicles often remain visible across consecutive video frames. To prevent a single gate passage from generating dozens of duplicate SQLite rows:

- `EventProcessor.is_duplicate_observation()` tracks `(plate_number, event_type, camera_id)` timestamps in an in-memory cache **and** verifies recent non-rejected records in SQLite.
- If the same plate is observed again at the same gate role within `duplicate_cooldown_seconds` (default `60` seconds), the repeated frame is suppressed (`action = "suppressed_duplicate"`).
- Observations of a different vehicle, or the same vehicle after cooldown expiration, or at the opposite gate (`EXIT_GATE_1`), are recorded normally.

---

## 5. Unresolved Entries & Manual Review

- If a vehicle has an `ENTRY` record without a subsequent `EXIT`, `database.search_vehicle()` reports its status conservatively as **"Unresolved (Entry recorded without subsequent Exit)"** rather than assuming physical campus presence.
- Operators use the **Manual Review Queue** in Streamlit to inspect the saved evidence crop, raw OCR, normalized OCR, and confidence scores, then **Confirm**, **Correct & Confirm**, or **Reject** the record. Every action is recorded in `review_audit_log`.
