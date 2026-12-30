"""Base storage interface for AutoXGBoost.

This module defines the abstract interface that all storage backends must implement.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from enum import Enum

from autoxgb._model_files import SIDECARS, check_model, model_checks


class StorageType(Enum):
    """Supported storage backend types."""

    LOCAL = "local"
    S3 = "s3"
    # Future backends (not yet implemented):
    # GCS = "gcs"
    # AZURE = "azure"
    # DATABASE = "database"


@dataclass
class StorageConfig:
    """Configuration for storage backend.

    Attributes:
        storage_type: Type of storage backend
        base_path: Base path/prefix for storage (local path or bucket prefix)
        credentials: Optional credentials dict (for cloud storage)
        options: Additional backend-specific options
    """

    storage_type: StorageType = StorageType.LOCAL
    base_path: str = "./data"
    credentials: Optional[Dict[str, str]] = None
    options: Dict[str, Any] = field(default_factory=dict)

    # S3-specific
    bucket: Optional[str] = None
    region: Optional[str] = None
    endpoint_url: Optional[str] = None  # For S3-compatible storage (MinIO, etc.)

    # Database-specific
    connection_string: Optional[str] = None


class StorageBackend(ABC):
    """Abstract base class for storage backends.

    All storage implementations (local, S3, GCS, database) must implement this interface.

    Example:
        >>> storage = LocalStorage(config)
        >>> storage.save("pipelines/my_pipeline.json", data)
        >>> content = storage.load("pipelines/my_pipeline.json")
        >>> storage.delete("pipelines/my_pipeline.json")
    """

    def __init__(self, config: StorageConfig):
        self.config = config

    @abstractmethod
    def save(
        self, key: str, data: Union[bytes, str, Dict], content_type: str = "application/json"
    ) -> str:
        """Save data to storage.

        Args:
            key: Storage key/path (e.g., "pipelines/abc123.json")
            data: Data to save (bytes, string, or dict for JSON)
            content_type: MIME type of the content

        Returns:
            Full path/URI of the saved object
        """
        pass

    @abstractmethod
    def load(self, key: str) -> Optional[bytes]:
        """Load data from storage.

        Args:
            key: Storage key/path

        Returns:
            Data as bytes, or None if not found
        """
        pass

    @abstractmethod
    def load_json(self, key: str) -> Optional[Dict]:
        """Load JSON data from storage.

        Args:
            key: Storage key/path

        Returns:
            Parsed JSON as dict, or None if not found
        """
        pass

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete data from storage.

        Args:
            key: Storage key/path

        Returns:
            True if deleted, False if not found
        """
        pass

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check if a key exists in storage.

        Args:
            key: Storage key/path

        Returns:
            True if exists, False otherwise
        """
        pass

    @abstractmethod
    def list(self, prefix: str = "", suffix: str = "") -> List[str]:
        """List keys in storage.

        Args:
            prefix: Filter by key prefix
            suffix: Filter by key suffix (e.g., ".json")

        Returns:
            List of matching keys
        """
        pass

    @abstractmethod
    def get_uri(self, key: str) -> str:
        """Get the full URI for a storage key.

        Args:
            key: Storage key/path

        Returns:
            Full URI (file://, s3://, etc.)
        """
        pass

    # Convenience methods for specific data types

    def save_pipeline(self, pipeline_id: str, data: Dict) -> str:
        """Save a pipeline definition."""
        key = f"pipelines/{pipeline_id}.json"
        return self.save(key, data, content_type="application/json")

    def load_pipeline(self, pipeline_id: str) -> Optional[Dict]:
        """Load a pipeline definition."""
        key = f"pipelines/{pipeline_id}.json"
        return self.load_json(key)

    def delete_pipeline(self, pipeline_id: str) -> bool:
        """Delete a pipeline definition."""
        key = f"pipelines/{pipeline_id}.json"
        return self.delete(key)

    @staticmethod
    def _key_to_id(key: str, prefix: str, suffix: str) -> str:
        """Strip only the leading folder prefix and trailing file extension from a storage key."""
        return key.removeprefix(prefix).removesuffix(suffix)

    def list_pipelines(self) -> List[str]:
        """List all pipeline IDs."""
        keys = self.list(prefix="pipelines/", suffix=".json")
        return [self._key_to_id(k, "pipelines/", ".json") for k in keys]

    def save_model(self, model_id: str, data: bytes) -> str:
        """Save a model file."""
        key = f"models/{model_id}.pkl"
        uri = self.save(key, data, content_type="application/octet-stream")
        checks = model_checks(data)
        for suffix, value in checks.items():
            self.save(key + suffix, value, content_type="text/plain")
        if ".sig" not in checks and self.exists(key + ".sig"):
            self.delete(key + ".sig")
        return uri

    def load_model(self, model_id: str, *, verify: bool = True) -> Optional[bytes]:
        """Check the stored bytes before returning them to the caller."""
        key = f"models/{model_id}.pkl"
        data = self.load(key)
        if data is not None:
            check_model(data, lambda suffix: self.load(key + suffix), verify=verify)
        return data

    def delete_model(self, model_id: str) -> bool:
        """Delete a model file."""
        key = f"models/{model_id}.pkl"
        if not self.delete(key):
            return False
        for suffix in SIDECARS:
            self.delete(key + suffix)
        return True

    def list_models(self) -> List[str]:
        """List all model IDs."""
        keys = self.list(prefix="models/", suffix=".pkl")
        return [self._key_to_id(k, "models/", ".pkl") for k in keys]

    def save_dataset(self, dataset_id: str, data: bytes, extension: str = ".csv") -> str:
        """Save a dataset file."""
        key = f"datasets/{dataset_id}{extension}"
        content_type = "text/csv" if extension == ".csv" else "application/octet-stream"
        return self.save(key, data, content_type=content_type)

    def load_dataset(self, dataset_id: str, extension: str = ".csv") -> Optional[bytes]:
        """Load a dataset file."""
        key = f"datasets/{dataset_id}{extension}"
        return self.load(key)

    def delete_dataset(self, dataset_id: str, extension: str = ".csv") -> bool:
        """Delete a dataset file."""
        key = f"datasets/{dataset_id}{extension}"
        return self.delete(key)

    def save_run(self, run_id: str, data: Dict) -> str:
        """Save a pipeline run result."""
        key = f"runs/{run_id}.json"
        return self.save(key, data, content_type="application/json")

    def load_run(self, run_id: str) -> Optional[Dict]:
        """Load a pipeline run result."""
        key = f"runs/{run_id}.json"
        return self.load_json(key)

    def list_runs(self, pipeline_id: Optional[str] = None) -> List[str]:
        """List all run IDs, optionally filtered by pipeline."""
        keys = self.list(prefix="runs/", suffix=".json")
        run_ids = [self._key_to_id(k, "runs/", ".json") for k in keys]

        if pipeline_id:
            # Filter by pipeline ID if we stored that info
            filtered = []
            for run_id in run_ids:
                run_data = self.load_run(run_id)
                if run_data and run_data.get("pipeline_id") == pipeline_id:
                    filtered.append(run_id)
            return filtered

        return run_ids
