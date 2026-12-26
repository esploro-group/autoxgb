"""Local filesystem storage backend."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from .base import StorageBackend, StorageConfig


class LocalStorage(StorageBackend):
    """Local filesystem storage implementation.

    Stores files on the local filesystem with the following structure:
        base_path/
            pipelines/
            models/
            datasets/
            runs/

    Example:
        >>> config = StorageConfig(base_path="./data")
        >>> storage = LocalStorage(config)
        >>> storage.save("pipelines/abc.json", {"name": "test"})
        >>> data = storage.load_json("pipelines/abc.json")
    """

    def __init__(self, config: StorageConfig):
        super().__init__(config)
        self.base_path = Path(config.base_path)
        self._ensure_directories()

    def _ensure_directories(self):
        """Create required subdirectories."""
        for subdir in ["pipelines", "models", "datasets", "runs"]:
            (self.base_path / subdir).mkdir(parents=True, exist_ok=True)

    def _get_full_path(self, key: str) -> Path:
        """Get full filesystem path for a key.

        Raises:
            ValueError: If the key is absolute or resolves outside ``base_path``.
        """
        base = self.base_path.resolve()
        path = (base / key).resolve()
        if Path(key).is_absolute() or not path.is_relative_to(base):
            raise ValueError(f"storage key must stay inside the storage folder: {key!r}")
        return self.base_path / key

    def save(
        self, key: str, data: Union[bytes, str, Dict], content_type: str = "application/json"
    ) -> str:
        """Save data to local filesystem."""
        path = self._get_full_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(data, dict):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
        elif isinstance(data, str):
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        else:
            with open(path, "wb") as f:
                f.write(data)

        return str(path)

    def load(self, key: str) -> Optional[bytes]:
        """Load data from local filesystem."""
        path = self._get_full_path(key)
        if not path.exists():
            return None

        with open(path, "rb") as f:
            return f.read()

    def load_json(self, key: str) -> Optional[Dict]:
        """Load JSON data from local filesystem."""
        path = self._get_full_path(key)
        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def delete(self, key: str) -> bool:
        """Delete file from local filesystem."""
        path = self._get_full_path(key)
        if not path.exists():
            return False

        path.unlink()
        return True

    def exists(self, key: str) -> bool:
        """Check if file exists."""
        return self._get_full_path(key).exists()

    def list(self, prefix: str = "", suffix: str = "") -> List[str]:
        """List files matching prefix and suffix.

        Raises:
            ValueError: If the prefix is absolute or resolves outside
                ``base_path``, as with the other storage methods.
        """
        if prefix:
            self._get_full_path(prefix)

        results = []

        # Determine search directory
        if prefix:
            search_dir = self.base_path / prefix.rstrip("/")
            if not search_dir.exists():
                # Maybe prefix is partial - search from parent
                search_dir = (
                    self.base_path / prefix.split("/")[0] if "/" in prefix else self.base_path
                )
        else:
            search_dir = self.base_path

        if not search_dir.exists():
            return []

        # Walk directory tree
        for path in search_dir.rglob("*"):
            if path.is_file():
                # Get key relative to base path
                key = path.relative_to(self.base_path).as_posix()

                # Apply filters
                if prefix and not key.startswith(prefix):
                    continue
                if suffix and not key.endswith(suffix):
                    continue

                results.append(key)

        return sorted(results)

    def get_uri(self, key: str) -> str:
        """Get file:// URI for a key."""
        path = self._get_full_path(key).absolute()
        return f"file://{path}"

    def get_local_path(self, key: str) -> Path:
        """Get the local filesystem path (convenience method for local storage)."""
        return self._get_full_path(key)
