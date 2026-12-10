# Database Design

## 1. Storage Engine

The prototype uses a local **SQLite** database stored at:

```text
database/vehicle_records.db
```

Foreign key enforcement (`PRAGMA foreign_keys = ON;`) and parameterized SQL queries are used across all operations in `database.py`. Timestamps are stored in ISO 8601 format with local timezone offset (e.g., `2026-12-10T09:15:00+05:30`).

---

## 2. Schema Definition

### Table 1: `vehicles`

Stores distinct vehicle identities separated from individual gate observations.

| Column | Type | Constraints | Purpose |
|---|---|---|---|
| `plate_number` | `TEXT` | `PRIMARY KEY` | Normalized registration identifier (e.g., `OD02AB1234`) |
| `vehicle_type` | `TEXT` | `NULL` | Optional vehicle category |
| `created_at` | `TEXT` | `NOT NULL` | ISO 8601 timestamp when first observed |

### Table 2: `vehicle_events`

Stores timestamped gate entry/exit observations and verification metadata.

| Column | Type | Constraints | Purpose |
|---|---|---|---|
| `event_id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique event identifier |
| `plate_number` | `TEXT` | `NOT NULL`, `FOREIGN KEY -> vehicles(plate_number)` | Associated normalized plate |
| `event_type` | `TEXT` | `NOT NULL`, `CHECK (event_type IN ('ENTRY', 'EXIT'))` | Gate direction from source role |
| `event_time` | `TEXT` | `NOT NULL` | ISO 8601 timestamp with timezone |
| `camera_id` | `TEXT` | `NOT NULL` | Configured source ID (e.g., `ENTRY_GATE_1`) |
| `detection_confidence` | `REAL` | `NULL` | YOLO bounding-box confidence (`0.0`–`1.0`) |
| `ocr_confidence` | `REAL` | `NULL` | EasyOCR text confidence (`0.0`–`1.0`) |
| `review_status` | `TEXT` | `NOT NULL`, `CHECK (review_status IN ('pending', 'confirmed', 'rejected'))` | Verification state |
| `evidence_path` | `TEXT` | `NULL` | Relative path to saved plate crop in `detected_plates/` |
| `raw_ocr_text` | `TEXT` | `NULL` | Unnormalized OCR output retained for review |
| `review_notes` | `TEXT` | `NULL` | Validation flags or operator notes |

### Table 3: `review_audit_log`

Maintains an immutable audit trail whenever an operator confirms, rejects, or corrects a plate reading.

| Column | Type | Constraints | Purpose |
|---|---|---|---|
| `audit_id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique audit entry ID |
| `event_id` | `INTEGER` | `NOT NULL`, `FOREIGN KEY -> vehicle_events(event_id)` | Reviewed event |
| `previous_plate` | `TEXT` | `NOT NULL` | Plate value before operator action |
| `new_plate` | `TEXT` | `NOT NULL` | Plate value after operator action |
| `previous_status` | `TEXT` | `NOT NULL` | Review status before action |
| `new_status` | `TEXT` | `NOT NULL` | Review status after action |
| `reviewer_note` | `TEXT` | `NULL` | Description of correction or decision |
| `changed_at` | `TEXT` | `NOT NULL` | ISO 8601 timestamp of review action |

---

## 3. Indexes

- `idx_vehicle_events_plate` on `vehicle_events(plate_number)`
- `idx_vehicle_events_time` on `vehicle_events(event_time)`
- `idx_vehicle_events_type` on `vehicle_events(event_type)`
- `idx_vehicle_events_status` on `vehicle_events(review_status)`
- `idx_vehicle_events_camera` on `vehicle_events(camera_id)`

---

## 4. Relationships

```text
vehicles (1) ──────< (N) vehicle_events (1) ──────< (N) review_audit_log
  plate_number          event_id, plate_number         audit_id, event_id
```

---

## 5. Example Records

**`vehicles`:**

| `plate_number` | `vehicle_type` | `created_at` |
|---|---|---|
| `OD02AB1234` | `NULL` | `2026-12-10T09:15:00+05:30` |

**`vehicle_events`:**

| `event_id` | `plate_number` | `event_type` | `event_time` | `camera_id` | `detection_confidence` | `ocr_confidence` | `review_status` | `raw_ocr_text` |
|---|---|---|---|---|---|---|---|---|
| `1` | `OD02AB1234` | `ENTRY` | `2026-12-10T09:15:00+05:30` | `ENTRY_GATE_1` | `0.89` | `0.92` | `confirmed` | `OD 02 AB 1234` |
| `2` | `OD02AB1234` | `EXIT` | `2026-12-10T17:10:00+05:30` | `EXIT_GATE_1` | `0.91` | `0.88` | `confirmed` | `OD02AB1234` |

---

## 6. Key Query Functions (`database.py`)

- `initialize_database()` — Safely creates tables and indexes if missing without altering existing data.
- `add_vehicle()` — Uses `INSERT OR IGNORE` so duplicate primary keys do not raise errors or overwrite `created_at`.
- `save_vehicle_event()` — Ensures parent vehicle exists, then inserts the event row.
- `get_all_events()` — Supports dynamic parameterized filtering by date range, plate substring, event type, camera ID, and review status.
- `search_vehicle()` — Aggregates total events, first/last observation timestamps, and unresolved entry/exit status for a single plate.
- `get_event_statistics()` — Calculates dashboard summary totals, daily entry/exit counts, camera counts, and unresolved entries using SQL aggregation.
- `update_review_status()` / `update_corrected_plate()` — Updates event records while writing before/after snapshots to `review_audit_log`.
- `export_events()` — Streams filtered event rows into RFC-4180 CSV format.
