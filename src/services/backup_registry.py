"""Phase B0: SQLite Database Backup and Manifest Generator."""

import sqlite3
import json
import os
from pathlib import Path
from src.core.paths import REGISTRY_DB_FILE, DATA_DIR


def backup_registry(db_file: Path = REGISTRY_DB_FILE, backup_dest: Path = None, manifest_dest: Path = None) -> dict:
    if not os.path.exists(db_file):
        raise FileNotFoundError(f"Source database '{db_file}' does not exist.")

    backup_path = backup_dest or (DATA_DIR / "registry.db.pre_phase_b_backup.db")
    manifest_path = manifest_dest or (DATA_DIR / "registry_pre_phase_b_manifest.json")

    src_conn = sqlite3.connect(str(db_file))
    src_conn.row_factory = sqlite3.Row

    # 1. Source integrity check
    src_integrity = src_conn.execute("PRAGMA integrity_check").fetchall()
    src_integrity_res = [dict(r) for r in src_integrity]
    if src_integrity_res != [{"integrity_check": "ok"}]:
        src_conn.close()
        raise RuntimeError(f"Source database failed integrity check: {src_integrity_res}")

    # 2. Check journal mode
    journal_mode = src_conn.execute("PRAGMA journal_mode").fetchone()[0]

    # 3. Create SQLite backup
    dst_conn = sqlite3.connect(str(backup_path))
    with dst_conn:
        src_conn.backup(dst_conn, pages=20, sleep=0.01)
    dst_conn.close()

    # 4. Verify backup integrity
    verify_conn = sqlite3.connect(str(backup_path))
    verify_conn.row_factory = sqlite3.Row
    backup_integrity = verify_conn.execute("PRAGMA integrity_check").fetchall()
    backup_integrity_res = [dict(r) for r in backup_integrity]
    if backup_integrity_res != [{"integrity_check": "ok"}]:
        verify_conn.close()
        src_conn.close()
        raise RuntimeError(f"Backup database failed integrity check: {backup_integrity_res}")

    # 5. Extract tables and schemas
    tables = [r[0] for r in verify_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    manifest = {
        "backup_file": str(backup_path),
        "created_at": "2026-10-09T12:40:00Z",
        "source_file": str(db_file),
        "journal_mode": journal_mode,
        "integrity_check": "ok",
        "tables": {},
        "dataset_versions": []
    }

    for t in tables:
        count = verify_conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        schema_row = verify_conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
        schema_sql = schema_row[0] if schema_row else ""
        manifest["tables"][t] = {"row_count": count, "schema": schema_sql}

    if "dataset_versions" in tables:
        rows = verify_conn.execute("SELECT * FROM dataset_versions ORDER BY rowid ASC").fetchall()
        for r in rows:
            manifest["dataset_versions"].append(dict(r))

    verify_conn.close()
    src_conn.close()

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"Verified Backup Location: {backup_path} ({os.path.getsize(backup_path)} bytes)")
    print(f"Manifest Generated: {manifest_path} ({len(manifest['dataset_versions'])} dataset versions)")
    return manifest


if __name__ == "__main__":
    backup_registry()
