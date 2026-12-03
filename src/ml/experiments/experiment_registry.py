import os
import json
import glob
import hashlib
from datetime import datetime
from src.core.paths import EXPERIMENTS_DIR

class ExperimentRegistry:
    """Local JSON File-Based Experiment Registry Manager."""

    INDEX_FILE = EXPERIMENTS_DIR / "registry.json"

    @classmethod
    def _compute_dataset_hash(cls, df_or_bytes) -> str:
        if isinstance(df_or_bytes, bytes):
            return hashlib.md5(df_or_bytes).hexdigest()[:12]
        elif hasattr(df_or_bytes, "to_csv"):
            return hashlib.md5(df_or_bytes.to_csv(index=False).encode("utf-8")).hexdigest()[:12]
        return "hash_unknown"

    @classmethod
    def generate_experiment_id(cls) -> str:
        cls._ensure_registry_dir()
        existing = cls.list_experiments()
        next_num = len(existing) + 1
        return f"EXP-{next_num:04d}"

    @classmethod
    def _ensure_registry_dir(cls):
        EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
        if not cls.INDEX_FILE.exists():
            with open(cls.INDEX_FILE, "w", encoding="utf-8") as f:
                json.dump([], f)

    @classmethod
    def save_experiment(cls, report_dict: dict) -> str:
        cls._ensure_registry_dir()
        exp_id = report_dict.get("experiment_id") or cls.generate_experiment_id()
        report_dict["experiment_id"] = exp_id
        report_dict["timestamp"] = report_dict.get("timestamp") or datetime.now().isoformat()

        filepath = EXPERIMENTS_DIR / f"{exp_id}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report_dict, f, indent=2)

        # Update index
        existing = cls.list_experiments()
        # Remove if ID exists (overwrite)
        existing = [item for item in existing if item.get("experiment_id") != exp_id]
        
        summary_item = {
            "experiment_id": exp_id,
            "title": report_dict.get("title", "Empirical Experiment"),
            "timestamp": report_dict.get("timestamp"),
            "task_type": report_dict.get("task_type"),
            "target_column": report_dict.get("target_column"),
            "champion_model": report_dict.get("champion_model"),
            "primary_metric": report_dict.get("primary_metric"),
            "champion_score": report_dict.get("champion_score"),
            "scenario_label": report_dict.get("scenario_label", "Baseline"),
            "dataset_version_id": report_dict.get("dataset_version_id"),
            "dataset_hash": report_dict.get("dataset_hash")
        }
        existing.append(summary_item)
        
        with open(cls.INDEX_FILE, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)

        return exp_id

    @classmethod
    def list_experiments(cls) -> list:
        cls._ensure_registry_dir()
        try:
            with open(cls.INDEX_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    @classmethod
    def get_experiment(cls, exp_id: str) -> dict:
        cls._ensure_registry_dir()
        filepath = EXPERIMENTS_DIR / f"{exp_id}.json"
        if not filepath.exists():
            return None
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
