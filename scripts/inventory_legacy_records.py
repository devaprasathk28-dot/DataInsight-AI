import json
from pathlib import Path

manifest_path = Path("data/registry_pre_phase_b_manifest.json")
with open(manifest_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total dataset_versions: {len(data['dataset_versions'])}")
print("-" * 100)
for v in data["dataset_versions"]:
    v_id = v["version_id"]
    src = v["source_filename"]
    rows = v["row_count"]
    cols = v["column_count"]
    tags = v["tags_json"]
    notes = v["notes"]
    created = v["created_at"]
    print(f"{v_id:<8} | rows: {rows:<6} | cols: {cols:<4} | created: {created[:19]} | tags: {tags:<25} | src: {src}")
