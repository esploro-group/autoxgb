"""Storage factory for creating and managing storage backends."""

import os
from typing import Optional

from .base import StorageBackend, StorageConfig, StorageType
from .local import LocalStorage

# Global storage instance
_storage: Optional[StorageBackend] = None
_config: Optional[StorageConfig] = None


def get_storage(config: Optional[StorageConfig] = None) -> StorageBackend:
    """Get or create a storage backend instance.

    This is the main entry point for getting a storage instance.
    Uses a singleton pattern - the first call creates the instance,
    subsequent calls return the same instance.

    Args:
        config: Storage configuration. If None, uses default local storage
                or previously configured storage.

    Returns:
        StorageBackend instance

    Example:
        >>> # Use default local storage
        >>> storage = get_storage()

        >>> # Configure S3 storage
        >>> config = StorageConfig(
        ...     storage_type=StorageType.S3,
        ...     bucket="my-bucket",
        ...     region="us-east-1"
        ... )
        >>> storage = get_storage(config)

        >>> # Use environment variables
        >>> # Set AUTOXGB_STORAGE_TYPE=s3
        >>> # Set AUTOXGB_S3_BUCKET=my-bucket
        >>> storage = get_storage()
    """
    global _storage, _config

    # If config provided, create new storage
    if config is not None:
        _config = config
        _storage = _create_storage(config)
        return _storage

    # Return existing storage if available
    if _storage is not None:
        return _storage

    # Create default storage from environment or local
    _config = _config_from_env()
    _storage = _create_storage(_config)
    return _storage


def configure_storage(config: StorageConfig) -> StorageBackend:
    """Configure the global storage backend.

    This explicitly sets the storage configuration and creates a new instance.

    Args:
        config: Storage configuration

    Returns:
        Configured StorageBackend instance
    """
    global _storage, _config
    _config = config
    _storage = _create_storage(config)
    return _storage


def _config_from_env() -> StorageConfig:
    """Create storage config from environment variables.

    Environment variables:
        AUTOXGB_STORAGE_TYPE: Storage type (local, s3)
        AUTOXGB_STORAGE_PATH: Base path for local storage
        AUTOXGB_S3_BUCKET: S3 bucket name
        AUTOXGB_S3_REGION: AWS region
        AUTOXGB_S3_ENDPOINT: S3 endpoint URL (for MinIO, etc.)
        AUTOXGB_AWS_ACCESS_KEY_ID: AWS access key
        AUTOXGB_AWS_SECRET_ACCESS_KEY: AWS secret key
    """
    raw_storage_type = os.environ.get("AUTOXGB_STORAGE_TYPE", "local")
    storage_type_str = raw_storage_type.strip().lower()

    try:
        storage_type = StorageType(storage_type_str)
    except ValueError as error:
        supported = ", ".join(member.value for member in StorageType)
        raise ValueError(
            f"Unsupported AUTOXGB_STORAGE_TYPE value: {raw_storage_type!r}. "
            f"Expected one of: {supported}."
        ) from error

    config = StorageConfig(
        storage_type=storage_type,
        base_path=os.environ.get("AUTOXGB_STORAGE_PATH", "./data"),
    )

    # S3 configuration
    if storage_type == StorageType.S3:
        config.bucket = os.environ.get("AUTOXGB_S3_BUCKET")
        config.region = os.environ.get("AUTOXGB_S3_REGION", "us-east-1")
        config.endpoint_url = os.environ.get("AUTOXGB_S3_ENDPOINT")

        aws_key = os.environ.get("AUTOXGB_AWS_ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY_ID")
        aws_secret = os.environ.get("AUTOXGB_AWS_SECRET_ACCESS_KEY") or os.environ.get(
            "AWS_SECRET_ACCESS_KEY"
        )

        if aws_key and aws_secret:
            config.credentials = {
                "aws_access_key_id": aws_key,
                "aws_secret_access_key": aws_secret,
            }

    return config


def _create_storage(config: StorageConfig) -> StorageBackend:
    """Create a storage backend from configuration.

    Args:
        config: Storage configuration

    Returns:
        StorageBackend instance

    Raises:
        ValueError: If storage type is not supported
        ImportError: If required dependencies are not installed
    """
    if config.storage_type == StorageType.LOCAL:
        return LocalStorage(config)

    elif config.storage_type == StorageType.S3:
        try:
            from .s3 import S3Storage

            return S3Storage(config)
        except ImportError:
            raise ImportError("S3 storage requires boto3. Install with: pip install boto3")

    else:
        raise ValueError(f"Unsupported storage type: {config.storage_type}")


def reset_storage():
    """Reset the global storage instance (mainly for testing)."""
    global _storage, _config
    _storage = None
    _config = None
