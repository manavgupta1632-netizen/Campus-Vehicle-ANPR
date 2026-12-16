import os
from dataclasses import replace

import pytest

import access
import config
import database
import maintenance
from utils import cleanup_old_evidence


@pytest.fixture
def admin(monkeypatch, tmp_path):
    monkeypatch.setattr(access, "STORE", tmp_path / "accounts.db")
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "records.db")
    monkeypatch.setattr(maintenance, "BACKUPS", tmp_path / "backups")
    access.create_user("admin", "test admin passphrase")
    return access.authenticate("admin", "test admin passphrase")


def test_expiry_and_revocation(admin):
    assert access.valid(admin, admin=True)
    assert not access.valid(replace(admin, active=admin.active-access.IDLE))
    assert not access.valid(replace(admin, started=admin.started-access.MAX_AGE))
    access.create_user("operator", "test operator passphrase", admin=admin)
    user = access.authenticate("operator", "test operator passphrase")
    assert access.valid(user) and not access.valid(user, admin=True)
    with pytest.raises(PermissionError):
        maintenance.snapshot(user)
    with pytest.raises(PermissionError):
        access.create_user("another", "test operator passphrase", admin=user)
    access.set_enabled(admin, user.name, False)
    assert not access.valid(user)
    assert access.authenticate("operator", "test operator passphrase") is None
    access.set_enabled(admin, user.name, True)
    assert not access.valid(user)


def test_setup_and_throttling(admin):
    with pytest.raises(ValueError):
        access.create_user("second", "test admin passphrase")
    with pytest.raises(ValueError):
        access.create_user("short", "tiny", admin=admin)
    for _ in range(5):
        assert access.authenticate("admin", "wrong") is None
    assert access.authenticate("admin", "test admin passphrase") is None


def test_restore_preserves_live_records(admin):
    database.initialize_database()
    database.save_vehicle_event("OD02AB1234", "ENTRY", "ENTRY_GATE_1", .8, .9)
    backup = maintenance.snapshot(admin)
    database.save_vehicle_event("OD02AB1234", "EXIT", "EXIT_GATE_1", .8, .9)
    restored = maintenance.restore_copy(admin, backup.name)
    assert len(database.get_all_events(db_path=restored)) == 1
    assert len(database.get_all_events()) == 2
    with pytest.raises(ValueError):
        maintenance.restore_copy(admin, "../accounts.db")


def test_retention_scope(tmp_path):
    crop = tmp_path / "20240101_121212_123456_GATE_ONE_OD02AB1234.jpg"
    other = tmp_path / "unrelated.jpg"
    for file in (crop, other):
        file.touch()
        os.utime(file, (1000000000, 1000000000))
    assert cleanup_old_evidence(tmp_path, 0) == 0
    assert cleanup_old_evidence(tmp_path, 1) == 1
    assert other.exists() and not crop.exists()
