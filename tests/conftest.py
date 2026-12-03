import os
import pytest
from pathlib import Path
from src.core.paths import DATA_DIR

@pytest.fixture(scope="session", autouse=True)
def setup_test_registry_db(tmp_path_factory):
    """
    Session-wide fixture ensuring all tests run against an isolated SQLite test database
    instead of production data/registry.db.
    """
    test_db_dir = tmp_path_factory.mktemp("test_registry_dir")
    test_db_file = test_db_dir / "isolated_test_registry.db"
    
    # Set environment variable
    old_env = os.environ.get("DATASET_REGISTRY_DB_PATH")
    os.environ["DATASET_REGISTRY_DB_PATH"] = str(test_db_file)
    
    # Initialize schema
    from src.services.dataset_version_service import DatasetVersionRegistry
    DatasetVersionRegistry.init_db(test_db_file)
    
    yield test_db_file
    
    # Restore environment variable
    if old_env is not None:
        os.environ["DATASET_REGISTRY_DB_PATH"] = old_env
    else:
        os.environ.pop("DATASET_REGISTRY_DB_PATH", None)

@pytest.fixture
def fresh_test_db(tmp_path):
    """Provides a fresh isolated database path for tests requiring a clean slate."""
    db_path = tmp_path / "fresh_isolated_registry.db"
    from src.services.dataset_version_service import DatasetVersionRegistry
    DatasetVersionRegistry.init_db(db_path)
    return db_path
