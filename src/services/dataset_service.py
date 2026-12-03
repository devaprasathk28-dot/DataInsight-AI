import os
import tempfile
from contextlib import contextmanager
from src.analyzers.dataset_analyzer import DatasetAnalyzer

class DatasetService:
    """Handles dataset file lifecycle and temporary storage."""

    @staticmethod
    @contextmanager
    def save_temp_upload(file_bytes, suffix=".csv"):
        """Save raw bytes to a temporary file and ensure cleanup upon exit."""
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            temp_file.write(file_bytes)
            temp_file.close()
            yield temp_file.name
        finally:
            if os.path.exists(temp_file.name):
                try:
                    os.remove(temp_file.name)
                except Exception:
                    pass

    @staticmethod
    def profile_dataset(file_path_or_df, target_column=None):
        """Returns structured full dataset intelligence payload."""
        return DatasetAnalyzer.analyze(file_path_or_df, target_column=target_column)
