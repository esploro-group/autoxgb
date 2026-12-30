"""S3 storage backend (requires boto3).

To use:
    pip install boto3

    config = StorageConfig(
        storage_type=StorageType.S3,
        bucket="my-bucket",
        region="us-east-1",
        base_path="autoxgb/",  # Optional prefix
    )
    storage = get_storage(config)
"""

from typing import Dict, List, Optional, Union

from .base import StorageBackend, StorageConfig


class S3Storage(StorageBackend):
    """AWS S3 storage implementation.

    Requires boto3 to be installed.
    """

    def __init__(self, config: StorageConfig):
        super().__init__(config)

        try:
            import boto3
        except ImportError:
            raise ImportError("S3 storage requires boto3. Install with: pip install boto3")

        if not config.bucket:
            raise ValueError("S3 storage requires 'bucket' in config")

        # Create S3 client
        client_kwargs: Dict[str, Optional[str]] = {"region_name": config.region or "us-east-1"}

        if config.endpoint_url:
            client_kwargs["endpoint_url"] = config.endpoint_url

        if config.credentials:
            client_kwargs["aws_access_key_id"] = config.credentials.get("aws_access_key_id")
            client_kwargs["aws_secret_access_key"] = config.credentials.get("aws_secret_access_key")

        self.s3 = boto3.client("s3", **client_kwargs)
        self.bucket = config.bucket
        self.prefix = config.base_path.strip("/") + "/" if config.base_path else ""

    def _get_full_key(self, key: str) -> str:
        """Get full S3 key with prefix."""
        return f"{self.prefix}{key}"

    def save(
        self, key: str, data: Union[bytes, str, Dict], content_type: str = "application/json"
    ) -> str:
        """Save data to S3."""
        import json

        full_key = self._get_full_key(key)

        if isinstance(data, dict):
            body = json.dumps(data, indent=2, default=str).encode("utf-8")
            content_type = "application/json"
        elif isinstance(data, str):
            body = data.encode("utf-8")
        else:
            body = data

        self.s3.put_object(
            Bucket=self.bucket,
            Key=full_key,
            Body=body,
            ContentType=content_type,
        )

        return f"s3://{self.bucket}/{full_key}"

    def load(self, key: str) -> Optional[bytes]:
        """Load data from S3."""
        from botocore.exceptions import ClientError

        full_key = self._get_full_key(key)

        try:
            response = self.s3.get_object(Bucket=self.bucket, Key=full_key)
            return response["Body"].read()
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                return None
            raise

    def load_json(self, key: str) -> Optional[Dict]:
        """Load JSON data from S3."""
        import json

        data = self.load(key)
        if data is None:
            return None

        try:
            return json.loads(data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def delete(self, key: str) -> bool:
        """Delete object from S3."""
        from botocore.exceptions import ClientError

        if not self.exists(key):
            return False

        full_key = self._get_full_key(key)

        try:
            self.s3.delete_object(Bucket=self.bucket, Key=full_key)
            return True
        except ClientError:
            return False

    def exists(self, key: str) -> bool:
        """Check if object exists in S3."""
        from botocore.exceptions import ClientError

        full_key = self._get_full_key(key)

        try:
            self.s3.head_object(Bucket=self.bucket, Key=full_key)
            return True
        except ClientError:
            return False

    def list(self, prefix: str = "", suffix: str = "") -> List[str]:
        """List objects in S3 matching prefix and suffix."""
        full_prefix = self._get_full_key(prefix)
        results = []

        paginator = self.s3.get_paginator("list_objects_v2")

        for page in paginator.paginate(Bucket=self.bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]

                # Remove our prefix to get relative key
                if self.prefix and key.startswith(self.prefix):
                    key = key[len(self.prefix) :]

                if suffix and not key.endswith(suffix):
                    continue

                results.append(key)

        return sorted(results)

    def get_uri(self, key: str) -> str:
        """Get S3 URI for a key."""
        full_key = self._get_full_key(key)
        return f"s3://{self.bucket}/{full_key}"
