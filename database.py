"""
SQLite database layer for the Smart University Vehicle Monitoring System.

Maintains two core tables (`vehicles` and `vehicle_events`) plus an audit table
(`review_audit_log`) so corrected OCR readings and operator review actions are
traceable without silently overwriting history.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import config
from utils import current_timestamp_iso, get_logger, normalize_plate_text

logger = get_logger("database")
_INITIALIZED_DB_PATHS: set[str] = set()


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager yielding a properly configured and closed SQLite connection."""
    resolved_path = Path(db_path) if db_path is not None else config.DATABASE_PATH
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        logger.error("SQLite transaction error on %s: %s", resolved_path, exc)
        raise
    finally:
        conn.close()


def initialize_database(db_path: Optional[Path] = None) -> Path:
    """
    Create tables, constraints, and indexes if they do not exist.
    Existing records are always preserved.
    """
    resolved_path = Path(db_path) if db_path is not None else config.DATABASE_PATH
    with get_connection(resolved_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS vehicles (
                plate_number TEXT PRIMARY KEY,
                vehicle_type TEXT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vehicle_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT NOT NULL,
                event_type TEXT NOT NULL CHECK (event_type IN ('ENTRY', 'EXIT')),
                event_time TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                detection_confidence REAL NULL,
                ocr_confidence REAL NULL,
                review_status TEXT NOT NULL CHECK (review_status IN ('pending', 'confirmed', 'rejected')),
                evidence_path TEXT NULL,
                raw_ocr_text TEXT NULL,
                review_notes TEXT NULL,
                FOREIGN KEY (plate_number) REFERENCES vehicles(plate_number)
                    ON DELETE CASCADE
                    ON UPDATE CASCADE
            );

            CREATE TABLE IF NOT EXISTS review_audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id INTEGER NOT NULL,
                previous_plate TEXT NOT NULL,
                new_plate TEXT NOT NULL,
                previous_status TEXT NOT NULL,
                new_status TEXT NOT NULL,
                reviewer_note TEXT NULL,
                changed_at TEXT NOT NULL,
                FOREIGN KEY (event_id) REFERENCES vehicle_events(event_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_vehicle_events_plate
                ON vehicle_events(plate_number);

            CREATE INDEX IF NOT EXISTS idx_vehicle_events_time
                ON vehicle_events(event_time);

            CREATE INDEX IF NOT EXISTS idx_vehicle_events_type
                ON vehicle_events(event_type);

            CREATE INDEX IF NOT EXISTS idx_vehicle_events_status
                ON vehicle_events(review_status);

            CREATE INDEX IF NOT EXISTS idx_vehicle_events_camera
                ON vehicle_events(camera_id);
            """
        )

        # Backward-compatible schema migration if an older table lacked optional columns
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(vehicle_events);").fetchall()
        }
        if "raw_ocr_text" not in existing_cols:
            conn.execute("ALTER TABLE vehicle_events ADD COLUMN raw_ocr_text TEXT NULL;")
        if "review_notes" not in existing_cols:
            conn.execute("ALTER TABLE vehicle_events ADD COLUMN review_notes TEXT NULL;")

    resolved_key = str(resolved_path.resolve())
    if resolved_key not in _INITIALIZED_DB_PATHS:
        _INITIALIZED_DB_PATHS.add(resolved_key)
        logger.info("Initialized SQLite database at %s", resolved_path)
    return resolved_path


def _normalize_storage_plate(plate_number: Optional[str]) -> str:
    """Normalize a plate string, using 'UNREADABLE' only when OCR produced empty text."""
    normalized = normalize_plate_text(plate_number)
    return normalized if normalized else "UNREADABLE"


def add_vehicle(
    plate_number: str,
    vehicle_type: Optional[str] = None,
    created_at: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> bool:
    """
    Insert a vehicle into `vehicles` if not already present.

    Returns True if a new row was inserted, False if the plate already existed.
    """
    initialize_database(db_path)
    normalized = _normalize_storage_plate(plate_number)
    timestamp = created_at or current_timestamp_iso()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO vehicles (plate_number, vehicle_type, created_at)
            VALUES (?, ?, ?);
            """,
            (normalized, vehicle_type, timestamp),
        )
        inserted = cursor.rowcount > 0
        if not inserted and vehicle_type:
            conn.execute(
                """
                UPDATE vehicles
                SET vehicle_type = COALESCE(vehicle_type, ?)
                WHERE plate_number = ?;
                """,
                (vehicle_type, normalized),
            )
    return inserted


def save_vehicle_event(
    plate_number: str,
    event_type: str,
    camera_id: str,
    detection_confidence: Optional[float] = None,
    ocr_confidence: Optional[float] = None,
    review_status: str = "pending",
    evidence_path: Optional[str] = None,
    event_time: Optional[str] = None,
    raw_ocr_text: Optional[str] = None,
    review_notes: Optional[str] = None,
    vehicle_type: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """
    Save an entry or exit observation in `vehicle_events`, creating the parent
    `vehicles` row if necessary. Returns the newly created `event_id`.
    """
    event_type_clean = (event_type or "").strip().upper()
    if event_type_clean not in config.VALID_EVENT_TYPES:
        raise ValueError(f"Invalid event_type '{event_type}'. Expected one of {config.VALID_EVENT_TYPES}.")

    status_clean = (review_status or "pending").strip().lower()
    if status_clean not in config.VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review_status '{review_status}'. Expected one of {config.VALID_REVIEW_STATUSES}."
        )

    camera_clean = (camera_id or config.DEFAULT_CAMERA_ID).strip()
    normalized = _normalize_storage_plate(plate_number)
    timestamp = event_time or current_timestamp_iso()

    initialize_database(db_path)
    add_vehicle(normalized, vehicle_type=vehicle_type, created_at=timestamp, db_path=db_path)

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO vehicle_events (
                plate_number,
                event_type,
                event_time,
                camera_id,
                detection_confidence,
                ocr_confidence,
                review_status,
                evidence_path,
                raw_ocr_text,
                review_notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                normalized,
                event_type_clean,
                timestamp,
                camera_clean,
                detection_confidence,
                ocr_confidence,
                status_clean,
                evidence_path,
                raw_ocr_text,
                review_notes,
            ),
        )
        event_id = int(cursor.lastrowid)

    logger.info(
        "Saved event #%d | plate=%s | type=%s | camera=%s | status=%s",
        event_id,
        normalized,
        event_type_clean,
        camera_clean,
        status_clean,
    )
    return event_id


def _rows_to_dicts(rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(row) for row in rows]


def get_all_events(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    plate_query: Optional[str] = None,
    event_type: Optional[str] = None,
    camera_id: Optional[str] = None,
    review_status: Optional[str] = None,
    limit: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve vehicle events filtered by date range, plate, type, source, or review status."""
    initialize_database(db_path)
    clauses: List[str] = []
    params: List[Any] = []

    if start_date:
        clauses.append("substr(ve.event_time, 1, 10) >= ?")
        params.append(start_date.strip())
    if end_date:
        clauses.append("substr(ve.event_time, 1, 10) <= ?")
        params.append(end_date.strip())
    if plate_query:
        normalized_query = normalize_plate_text(plate_query)
        search_token = normalized_query if normalized_query else plate_query.strip().upper()
        clauses.append("ve.plate_number LIKE ?")
        params.append(f"%{search_token}%")
    if event_type and event_type.strip().upper() in config.VALID_EVENT_TYPES:
        clauses.append("ve.event_type = ?")
        params.append(event_type.strip().upper())
    if camera_id and camera_id.strip() and camera_id.strip().upper() != "ALL":
        clauses.append("ve.camera_id = ?")
        params.append(camera_id.strip())
    if review_status and review_status.strip().lower() in config.VALID_REVIEW_STATUSES:
        clauses.append("ve.review_status = ?")
        params.append(review_status.strip().lower())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = f"LIMIT {int(limit)}" if limit and int(limit) > 0 else ""

    query = f"""
        SELECT
            ve.event_id,
            ve.plate_number,
            ve.event_type,
            ve.event_time,
            ve.camera_id,
            ve.detection_confidence,
            ve.ocr_confidence,
            ve.review_status,
            ve.evidence_path,
            ve.raw_ocr_text,
            ve.review_notes,
            v.vehicle_type,
            v.created_at AS vehicle_created_at
        FROM vehicle_events ve
        LEFT JOIN vehicles v ON ve.plate_number = v.plate_number
        {where_sql}
        ORDER BY ve.event_time DESC, ve.event_id DESC
        {limit_sql};
    """

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return _rows_to_dicts(rows)


def last_matching_time(plate: str, role: str, camera: str, at: str, db_path=None):
    """Find the previous exact observation, including when replaying older footage."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("""
            SELECT event_time FROM vehicle_events
            WHERE plate_number = ? AND event_type = ? AND camera_id = ?
              AND review_status != 'rejected' AND julianday(event_time) <= julianday(?)
            ORDER BY julianday(event_time) DESC, event_id DESC LIMIT 1
        """, (plate, role, camera, at)).fetchone()
    return row["event_time"] if row else None


def get_vehicle_history(plate_number: str, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Retrieve complete chronological event history (newest first) for an exact normalized plate."""
    initialize_database(db_path)
    normalized = _normalize_storage_plate(plate_number)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                event_id,
                plate_number,
                event_type,
                event_time,
                camera_id,
                detection_confidence,
                ocr_confidence,
                review_status,
                evidence_path,
                raw_ocr_text,
                review_notes
            FROM vehicle_events
            WHERE plate_number = ?
            ORDER BY event_time DESC, event_id DESC;
            """,
            (normalized,),
        ).fetchall()
    return _rows_to_dicts(rows)


def search_vehicle(plate_number: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Search for a vehicle by registration number and return its profile, summary stats,
    unresolved entry/exit status, and event history. Returns None if not found.
    """
    initialize_database(db_path)
    normalized = _normalize_storage_plate(plate_number)

    with get_connection(db_path) as conn:
        vehicle_row = conn.execute(
            "SELECT plate_number, vehicle_type, created_at FROM vehicles WHERE plate_number = ?;",
            (normalized,),
        ).fetchone()

    events = get_vehicle_history(normalized, db_path=db_path)
    if vehicle_row is None and not events:
        return None

    # Determine unresolved status conservatively rather than assuming campus location
    non_rejected = [e for e in events if e["review_status"] != "rejected"]
    unresolved_status = "No active events"
    if non_rejected:
        latest = non_rejected[0]
        if latest["review_status"] == "pending":
            unresolved_status = "Unresolved (Latest observation pending manual review)"
        elif latest["event_type"] == "ENTRY":
            unresolved_status = "Unresolved (Entry recorded without subsequent Exit)"
        else:
            unresolved_status = "Exited (Latest confirmed/logged event is EXIT)"

    timestamps = [e["event_time"] for e in events]
    return {
        "plate_number": normalized,
        "vehicle_type": vehicle_row["vehicle_type"] if vehicle_row else None,
        "created_at": vehicle_row["created_at"] if vehicle_row else None,
        "total_events": len(events),
        "first_observation": min(timestamps) if timestamps else None,
        "last_observation": max(timestamps) if timestamps else None,
        "latest_event_type": events[0]["event_type"] if events else None,
        "campus_status": unresolved_status,
        "events": events,
    }


def get_recent_events(limit: int = 20, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return the most recent vehicle events."""
    return get_all_events(limit=limit, db_path=db_path)


def get_event_statistics(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute real aggregate statistics from the SQLite database."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_events,
                SUM(CASE WHEN event_type = 'ENTRY' AND review_status = 'confirmed' THEN 1 ELSE 0 END) AS total_entries,
                SUM(CASE WHEN event_type = 'EXIT' AND review_status = 'confirmed' THEN 1 ELSE 0 END) AS total_exits,
                COUNT(DISTINCT CASE WHEN review_status = 'confirmed' THEN plate_number END) AS unique_plates,
                SUM(CASE WHEN review_status = 'pending' THEN 1 ELSE 0 END) AS pending_reviews,
                SUM(CASE WHEN review_status = 'confirmed' THEN 1 ELSE 0 END) AS confirmed_events,
                SUM(CASE WHEN review_status = 'rejected' THEN 1 ELSE 0 END) AS rejected_events
            FROM vehicle_events;
            """
        ).fetchone()

        daily_rows = conn.execute(
            """
            SELECT
                substr(event_time, 1, 10) AS event_date,
                SUM(CASE WHEN event_type = 'ENTRY' AND review_status = 'confirmed' THEN 1 ELSE 0 END) AS entries,
                SUM(CASE WHEN event_type = 'EXIT' AND review_status = 'confirmed' THEN 1 ELSE 0 END) AS exits
            FROM vehicle_events
            GROUP BY substr(event_time, 1, 10)
            ORDER BY event_date ASC;
            """
        ).fetchall()

        camera_rows = conn.execute(
            """
            SELECT
                camera_id,
                COUNT(*) AS event_count,
                MAX(event_time) AS last_seen
            FROM vehicle_events
            GROUP BY camera_id
            ORDER BY event_count DESC;
            """
        ).fetchall()

        # Count vehicles whose latest confirmed event is ENTRY (unresolved exit)
        unresolved_row = conn.execute(
            """
            SELECT COUNT(*) AS unresolved_entries
            FROM (
                SELECT
                    plate_number,
                    event_type,
                    ROW_NUMBER() OVER (
                        PARTITION BY plate_number
                        ORDER BY event_time DESC, event_id DESC
                    ) AS rn
                FROM vehicle_events
                WHERE review_status = 'confirmed'
                  AND plate_number != 'UNREADABLE'
            ) latest
            WHERE latest.rn = 1 AND latest.event_type = 'ENTRY';
            """
        ).fetchone()

    return {
        "total_events": int(summary_row["total_events"] or 0),
        "total_entries": int(summary_row["total_entries"] or 0),
        "total_exits": int(summary_row["total_exits"] or 0),
        "unique_plates": int(summary_row["unique_plates"] or 0),
        "pending_reviews": int(summary_row["pending_reviews"] or 0),
        "confirmed_events": int(summary_row["confirmed_events"] or 0),
        "rejected_events": int(summary_row["rejected_events"] or 0),
        "unresolved_entries": int(unresolved_row["unresolved_entries"] or 0),
        "daily_counts": _rows_to_dicts(daily_rows),
        "camera_counts": _rows_to_dicts(camera_rows),
    }


def get_pending_reviews(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return all vehicle events currently awaiting manual review."""
    return get_all_events(review_status="pending", db_path=db_path)


def update_review_status(
    event_id: int,
    new_status: str,
    reviewer_note: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> bool:
    """Update an event's review_status and record the transition in `review_audit_log`."""
    status_clean = (new_status or "").strip().lower()
    if status_clean not in config.VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review_status '{new_status}'. Expected one of {config.VALID_REVIEW_STATUSES}."
        )

    initialize_database(db_path)
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT plate_number, review_status FROM vehicle_events WHERE event_id = ?;",
            (int(event_id),),
        ).fetchone()
        if existing is None:
            return False

        conn.execute(
            """
            UPDATE vehicle_events
            SET review_status = ?,
                review_notes = trim(COALESCE(review_notes, '') || ' ' || COALESCE(?, ''))
            WHERE event_id = ?;
            """,
            (status_clean, reviewer_note, int(event_id)),
        )
        conn.execute(
            """
            INSERT INTO review_audit_log (
                event_id, previous_plate, new_plate, previous_status, new_status, reviewer_note, changed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                int(event_id),
                existing["plate_number"],
                existing["plate_number"],
                existing["review_status"],
                status_clean,
                reviewer_note,
                current_timestamp_iso(),
            ),
        )

    logger.info("Updated event #%d review_status -> %s", event_id, status_clean)
    return True


def update_corrected_plate(
    event_id: int,
    corrected_plate: str,
    new_status: str = "confirmed",
    reviewer_note: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> bool:
    """
    Correct an uncertain plate number on an event, ensure the corrected plate exists
    in `vehicles`, and log the before/after values in `review_audit_log`.
    """
    normalized_new = normalize_plate_text(corrected_plate)
    if not normalized_new:
        raise ValueError("Corrected plate number cannot be empty.")

    status_clean = (new_status or "confirmed").strip().lower()
    if status_clean not in config.VALID_REVIEW_STATUSES:
        raise ValueError(
            f"Invalid review_status '{new_status}'. Expected one of {config.VALID_REVIEW_STATUSES}."
        )

    initialize_database(db_path)
    now_iso = current_timestamp_iso()
    add_vehicle(normalized_new, created_at=now_iso, db_path=db_path)

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT plate_number, review_status FROM vehicle_events WHERE event_id = ?;",
            (int(event_id),),
        ).fetchone()
        if existing is None:
            return False

        note_text = reviewer_note or f"Operator corrected plate from {existing['plate_number']} to {normalized_new}"
        conn.execute(
            """
            UPDATE vehicle_events
            SET plate_number = ?,
                review_status = ?,
                review_notes = trim(COALESCE(review_notes, '') || ' ' || ?)
            WHERE event_id = ?;
            """,
            (normalized_new, status_clean, note_text, int(event_id)),
        )
        conn.execute(
            """
            INSERT INTO review_audit_log (
                event_id, previous_plate, new_plate, previous_status, new_status, reviewer_note, changed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                int(event_id),
                existing["plate_number"],
                normalized_new,
                existing["review_status"],
                status_clean,
                note_text,
                now_iso,
            ),
        )

    logger.info(
        "Corrected event #%d plate: %s -> %s (status=%s)",
        event_id,
        existing["plate_number"],
        normalized_new,
        status_clean,
    )
    return True


def get_audit_history(
    event_id: Optional[int] = None,
    limit: int = 50,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve operator review and OCR correction audit logs."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        if event_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM review_audit_log
                WHERE event_id = ?
                ORDER BY audit_id DESC
                LIMIT ?;
                """,
                (int(event_id), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM review_audit_log
                ORDER BY audit_id DESC
                LIMIT ?;
                """,
                (int(limit),),
            ).fetchall()
    return _rows_to_dicts(rows)


def delete_event(event_id: int, db_path: Optional[Path] = None) -> bool:
    """Delete a specific event record by event_id."""
    initialize_database(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "DELETE FROM vehicle_events WHERE event_id = ?;",
            (int(event_id),),
        )
        deleted = cursor.rowcount > 0
    if deleted:
        logger.info("Deleted event #%d", event_id)
    return deleted


def export_events(
    output_path: Optional[Path] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    plate_query: Optional[str] = None,
    event_type: Optional[str] = None,
    camera_id: Optional[str] = None,
    review_status: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> str:
    """
    Export filtered vehicle events to CSV format.
    If `output_path` is provided, writes the CSV file to disk as well.
    Returns the CSV text.
    """
    events = get_all_events(
        start_date=start_date,
        end_date=end_date,
        plate_query=plate_query,
        event_type=event_type,
        camera_id=camera_id,
        review_status=review_status,
        db_path=db_path,
    )

    fieldnames = [
        "event_id",
        "plate_number",
        "event_type",
        "event_time",
        "camera_id",
        "detection_confidence",
        "ocr_confidence",
        "review_status",
        "raw_ocr_text",
        "evidence_path",
        "review_notes",
    ]

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in events:
        writer.writerow(row)

    csv_content = buffer.getvalue()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(csv_content, encoding="utf-8")
        logger.info("Exported %d event rows to %s", len(events), output_path)
    return csv_content
