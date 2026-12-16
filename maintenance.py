"""Snapshot the vehicle database or restore a verified snapshot to a new file."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import access
import config
from utils import cleanup_old_evidence

BACKUPS = config.BASE_DIR / "database" / "backups"


def _copy(source, target):
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as src:
        names = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"vehicles", "vehicle_events", "review_audit_log"} <= names:
            raise ValueError("Expected a vehicle records database.")
        target.touch(exist_ok=False)
        try:
            with closing(sqlite3.connect(target)) as dst:
                src.backup(dst)
                if dst.execute("PRAGMA integrity_check").fetchone() != ("ok",) or dst.execute(
                        "PRAGMA foreign_key_check").fetchone():
                    raise ValueError("Database integrity check failed.")
        except Exception:
            target.unlink(missing_ok=True)
            raise
    return target


def snapshot(admin):
    access.require_admin(admin)
    BACKUPS.mkdir(parents=True, exist_ok=True)
    return _copy(config.DATABASE_PATH, BACKUPS / datetime.now().strftime("records_%Y%m%d_%H%M%S_%f.db"))


def restore_copy(admin, name):
    access.require_admin(admin)
    source = BACKUPS / name
    if source.resolve().parent != BACKUPS.resolve() or source not in BACKUPS.glob("records_*.db"):
        raise ValueError("Select a local records backup.")
    target = config.DATABASE_PATH.with_name(datetime.now().strftime("restored_%Y%m%d_%H%M%S_%f.db"))
    return _copy(source, target)


def retain():
    settings = config.load_runtime_settings()
    return cleanup_old_evidence(config.EVIDENCE_DIRECTORY, settings.evidence_retention_days)


if __name__ == "__main__":
    print(f"Expired evidence removed: {retain()}")
