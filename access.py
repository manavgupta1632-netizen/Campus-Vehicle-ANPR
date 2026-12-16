"""Local dashboard identities. Run python access.py to initialize the administrator."""
import getpass
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass

import config

STORE = config.BASE_DIR / "database" / "accounts.db"
IDLE = 15 * 60
MAX_AGE = 8 * 3600


@contextmanager
def accounts():
    STORE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(STORE, timeout=10)
    try:
        with conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS accounts (
                name TEXT PRIMARY KEY, role TEXT NOT NULL, salt BLOB NOT NULL,
                digest BLOB NOT NULL, enabled INTEGER DEFAULT 1, version INTEGER DEFAULT 1,
                failures INTEGER DEFAULT 0, retry REAL DEFAULT 0)""")
            yield conn
    finally:
        conn.close()


def derive(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000)


@dataclass(frozen=True)
class Session:
    name: str
    role: str
    version: int
    started: float
    active: float


def valid(session, admin=False):
    now = time.monotonic()
    if not isinstance(session, Session) or now-session.active >= IDLE or now-session.started >= MAX_AGE:
        return False
    if admin and session.role != "admin":
        return False
    with accounts() as db:
        return bool(db.execute("SELECT 1 FROM accounts WHERE name=? AND role=? AND version=? AND enabled=1",
                               (session.name, session.role, session.version)).fetchone())


def require_admin(session):
    if not valid(session, admin=True):
        raise PermissionError("An active administrator session is required.")


def create_user(name, password, *, admin=None):
    name = name.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{2,39}", name):
        raise ValueError("Use 3 to 40 letters, digits, dots, underscores or hyphens. Start with a letter or digit.")
    if not 15 <= len(password) <= 256:
        raise ValueError("Choose a passphrase of 15 to 256 characters.")
    if admin is not None:
        require_admin(admin)
    salt = secrets.token_bytes(16)
    digest = derive(password, salt)
    with accounts() as db:
        db.execute("BEGIN IMMEDIATE")
        if admin is None and db.execute("SELECT 1 FROM accounts").fetchone():
            raise ValueError("Administrator already initialized.")
        try:
            db.execute("INSERT INTO accounts(name,role,salt,digest) VALUES(?,?,?,?)",
                       (name, "admin" if admin is None else "operator", salt, digest))
        except sqlite3.IntegrityError:
            raise ValueError("Username already exists.") from None


def authenticate(name, password):
    name = name.strip().lower()
    with accounts() as db:
        row = db.execute("SELECT role,salt,digest,enabled,version,retry FROM accounts WHERE name=?",
                         (name,)).fetchone()
        if row and row[5] > time.time():
            return None
        digest = derive(password[:257], row[1] if row else bytes(16))
        if not row or not row[3]:
            return None
        if not hmac.compare_digest(digest, row[2]):
            db.execute("""UPDATE accounts SET failures=failures+1,
                retry=CASE WHEN failures>=4 THEN ? ELSE retry END WHERE name=?""",
                       (time.time()+60, name))
            return None
        db.execute("UPDATE accounts SET failures=0,retry=0 WHERE name=?", (name,))
        now = time.monotonic()
        return Session(name, row[0], row[4], now, now)


def set_enabled(admin, name, enabled):
    require_admin(admin)
    with accounts() as db:
        db.execute("UPDATE accounts SET enabled=?,version=version+1 WHERE name=? AND role='operator'",
                   (int(enabled), name))


if __name__ == "__main__":
    import sys
    if not sys.stdin.isatty():
        raise SystemExit("Run setup in an interactive terminal.")
    username = input("Administrator username: ")
    secret = getpass.getpass("Passphrase (15 or more characters): ")
    if secret != getpass.getpass("Repeat passphrase: "):
        raise SystemExit("Passphrases did not match.")
    try:
        create_user(username, secret)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print("Administrator created. Sign in from the dashboard.")
