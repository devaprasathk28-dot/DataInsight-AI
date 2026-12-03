import sqlite3
import json

conn = sqlite3.connect('data/registry.db')
conn.row_factory = sqlite3.Row
cur = conn.cursor()
cur.execute('SELECT version_id, source_filename, row_count, column_count, source_type, lifecycle_state, verification_state, dataset_hash, created_at FROM dataset_versions ORDER BY version_id ASC')
records = [dict(r) for r in cur.fetchall()]
print(f"TOTAL_RECORDS: {len(records)}")
for r in records:
    print(f"{r['version_id']} | {r['source_filename']} | rows={r['row_count']} | cols={r['column_count']} | {r['source_type']} | {r['lifecycle_state']} | {r['verification_state']} | hash={r['dataset_hash'][:12]}...")
conn.close()
