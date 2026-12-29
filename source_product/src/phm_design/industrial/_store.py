"""Transactional, local, content-addressed storage. No executable model files."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256

from ..industrial_contracts.contracts import HASH, IDENT, _canonical, _fingerprint
from .telemetry import _read, require

# A PHM database is private to one fleet, one data contract and one acceptance policy.
_APPLICATION = 0x50484D33
_TABLES = (
    "CREATE TABLE signals (digest TEXT PRIMARY KEY, payload BLOB NOT NULL)",
    "CREATE TABLE versions (version TEXT PRIMARY KEY, body TEXT NOT NULL)",
    "CREATE TABLE transitions (revision INTEGER PRIMARY KEY, action TEXT NOT NULL,"
    " previous TEXT, active TEXT NOT NULL REFERENCES versions(version))",
)


@contextmanager
def transaction(path, *, write=False, create=False):
    """Readers see the last committed revision. Serialize changes before reading it."""
    require(not path.is_symlink(), "REGISTRY_SYMLINK")
    created = False
    if create and not path.exists():
        # Never initialize an unrelated existing SQLite database.
        try:
            path.touch(mode=0o600, exist_ok=False)
            created = True
        except FileExistsError:
            pass
    require(path.is_file(), "REGISTRY_MISSING")
    mode = "rw" if write else "ro"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode,
                                 uri=True, isolation_level=None, timeout=10)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        app = db.execute("PRAGMA application_id").fetchone()[0]
        if app == 0 and created and path.stat().st_size == 0:
            for statement in _TABLES:
                db.execute(statement)
            db.execute(f"PRAGMA application_id={_APPLICATION}")
            db.execute("PRAGMA user_version=1")
            db.commit()
            db.execute("BEGIN IMMEDIATE")
        else:
            require(app == _APPLICATION and db.execute("PRAGMA user_version").fetchone()[0] == 1,
                    "NOT_A_MODEL_REGISTRY")
        yield db
        db.commit()


def head(db):
    revision, active = 0, None
    for seq, action, previous, target in db.execute(
            "SELECT revision,action,previous,active FROM transitions ORDER BY revision"):
        require(seq == revision + 1 and previous == active, "CORRUPT_VERSION_CHAIN")
        doc = snapshot(db, target)
        require(doc["report"]["gate"]["passed"] is True, "UNAPPROVED_ACTIVE_MODEL")
        if action == "ACTIVATE":
            require(doc["parent"] == previous and doc["basis_revision"] == revision,
                    "CORRUPT_ACTIVATION")
        else:
            require(action == "ROLLBACK" and previous is not None
                    and snapshot(db, previous)["parent"] == target, "CORRUPT_ROLLBACK")
        revision, active = seq, target
    return revision, active


def snapshot(db, version):
    require(isinstance(version, str) and HASH.fullmatch(version), "VERSION_IDENTIFIER")
    row = db.execute("SELECT body FROM versions WHERE version=?", (version,)).fetchone()
    require(row is not None, "VERSION_NOT_FOUND")
    doc = json.loads(row[0])
    require(_fingerprint(doc) == version, "CORRUPT_VERSION")
    return doc


def versions(db):
    for (version,) in db.execute("SELECT version FROM versions ORDER BY rowid"):
        yield version, snapshot(db, version)


def _relative(record):
    rid, role = record["record_id"], record["role"]
    require(isinstance(rid, str) and IDENT.fullmatch(rid)
            and role in ("TRAIN", "CALIBRATION"), "INVALID_SNAPSHOT_ENTRY")
    return role.lower() + "/" + rid + ".csv"


def save(db, project, doc):
    """Keep only TRAIN and CALIBRATION observations. Share identical bytes across versions."""
    version = _fingerprint(doc)
    for row in doc["cards"]["calibration"]["records"]:
        digest = row["source_sha256"]
        payload = _read(project / _relative(row), digest)
        stored = db.execute("SELECT payload FROM signals WHERE digest=?", (digest,)).fetchone()
        if stored:
            require(payload == stored[0], "CORRUPT_SAVED_SIGNAL")
        else:
            db.execute("INSERT INTO signals VALUES (?,?)", (digest, payload))
    db.execute("INSERT INTO versions VALUES (?,?)", (version, _canonical(doc)))
    return version


def materialize(db, doc, root):
    """Restore an input snapshot in a private temporary folder with no validation file."""
    root.mkdir()
    for role in ("train", "calibration"):
        (root / role).mkdir()
    for name in ("equipment", "trial", "monitor", "train", "calibration"):
        (root / (name + ".json")).write_text(_canonical(doc["cards"][name]), encoding="utf-8")
    for row in doc["cards"]["calibration"]["records"]:
        digest = row["source_sha256"]
        data = db.execute("SELECT payload FROM signals WHERE digest=?", (digest,)).fetchone()
        require(data and sha256(data[0]).hexdigest() == digest, "CORRUPT_SAVED_SIGNAL")
        with (root / _relative(row)).open("xb") as out:
            out.write(data[0])


def switch(db, action, version):
    rev, previous = head(db)
    db.execute("INSERT INTO transitions VALUES (?,?,?,?)", (rev + 1, action, previous, version))
    return {"schema": "phm.autogen.industrial-transition.v1", "action": action,
            "revision": rev + 1, "previous": previous, "active": version,
            "production_approved": False}
