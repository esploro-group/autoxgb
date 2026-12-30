"""Model registry for versioning and tracking models.

This module provides a simple file-based model registry:
- Model versioning
- Metadata tracking
- Model promotion (staging, production)
- Model comparison
"""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

STAGES = ("development", "staging", "production")


def _validate_stage(stage: str) -> None:
    """Validate a model stage before registry state is changed."""
    if stage not in STAGES:
        raise ValueError(f"Invalid stage {stage!r}; allowed stages are: {', '.join(STAGES)}")


class ModelRegistry:
    """File-based model registry for tracking model versions.

    Manages model lifecycle including:
    - Registration and versioning
    - Metadata tracking
    - Stage promotion (development, staging, production)
    - Model comparison

    Args:
        registry_dir: Directory to store registry data
        model_name: Name of the model

    Raises:
        ValueError: If ``model_name`` is not a single non-empty folder name.

    Example:
        >>> registry = ModelRegistry(registry_dir="./model_registry", model_name="churn_model")
        >>> version = registry.register_model(
        ...     model_path="model.pkl",
        ...     metrics={"accuracy": 0.92, "f1_score": 0.90},
        ...     metadata={"training_samples": 10000}
        ... )
        >>> registry.promote_model(version, stage="production")
    """

    def __init__(
        self,
        registry_dir: Union[str, Path],
        model_name: str,
    ):
        if (
            not isinstance(model_name, str)
            or not model_name
            or model_name in {".", ".."}
            or "/" in model_name
            or "\\" in model_name
        ):
            raise ValueError(f"model_name must be a single folder name, got {model_name!r}")

        self.registry_dir = Path(registry_dir)
        self.model_name = model_name
        self.model_dir = self.registry_dir / model_name

        # Create directories
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.model_dir / "metadata.json"

        # Load or initialize metadata
        self.metadata = self._load_metadata()

    def _load_metadata(self) -> Dict[str, Any]:
        """Load registry metadata."""
        if self.metadata_file.exists():
            with open(self.metadata_file, "r") as f:
                metadata: Dict[str, Any] = json.load(f)
            # Recover the counter before a deletion can remove the highest legacy version.
            if "next_version" not in metadata:
                numbers = (int(v["version"][1:]) for v in metadata["versions"])
                metadata["next_version"] = max(numbers, default=0) + 1
            return metadata
        else:
            return {
                "model_name": self.model_name,
                "versions": [],
                "next_version": 1,
                "stages": {},
            }

    def _save_metadata(self) -> None:
        """Save registry metadata."""
        with open(self.metadata_file, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)

    def register_model(
        self,
        model_path: Union[str, Path],
        metrics: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        stage: str = "development",
    ) -> str:
        """Register a new model version.

        Args:
            model_path: Path to model file
            metrics: Performance metrics
            metadata: Additional metadata
            stage: Initial stage ("development", "staging", "production")

        Returns:
            Version identifier
        """
        _validate_stage(stage)
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Generate version
        version = f"v{self.metadata['next_version']}"
        timestamp = datetime.now()

        # Copy model file
        version_dir = self.model_dir / version
        version_dir.mkdir(exist_ok=True)
        dest_path = version_dir / model_path.name
        shutil.copy2(model_path, dest_path)

        def numeric_values(values: Dict[str, Any]) -> Dict[str, Any]:
            """Keep NumPy numbers numeric when the registry is saved as JSON."""
            return {
                name: value.item() if isinstance(value, (np.integer, np.floating)) else value
                for name, value in values.items()
            }

        # Create version record
        version_record = {
            "version": version,
            "model_path": str(dest_path),
            "registered_at": timestamp.isoformat(),
            "stage": stage,
            "metrics": numeric_values(metrics or {}),
            "metadata": numeric_values(metadata or {}),
        }

        # Add to metadata
        self.metadata["versions"].append(version_record)
        self.metadata["next_version"] += 1

        # Set stage
        if stage not in self.metadata["stages"]:
            self.metadata["stages"][stage] = []
        self.metadata["stages"][stage].append(version)

        self._save_metadata()

        return version

    def get_model(
        self,
        version: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Get model by version or stage.

        Args:
            version: Specific version to retrieve
            stage: Stage to get latest model from

        Returns:
            Model information dictionary or None
        """
        if version:
            for v in self.metadata["versions"]:
                if v["version"] == version:
                    return v
            return None

        elif stage:
            # Get latest model in stage
            if stage in self.metadata["stages"] and self.metadata["stages"][stage]:
                latest_version = self.metadata["stages"][stage][-1]
                return self.get_model(version=latest_version)
            return None

        else:
            # Get latest version
            if self.metadata["versions"]:
                return self.metadata["versions"][-1]
            return None

    def promote_model(
        self,
        version: str,
        stage: str,
    ) -> bool:
        """Promote model to a different stage.

        Args:
            version: Version to promote
            stage: Target stage ("development", "staging", "production")

        Returns:
            True if successful, False otherwise
        """
        _validate_stage(stage)
        # Find version
        version_record = None
        for v in self.metadata["versions"]:
            if v["version"] == version:
                version_record = v
                break

        if not version_record:
            return False

        # Remove from current stage
        current_stage = version_record["stage"]
        if current_stage in self.metadata["stages"]:
            if version in self.metadata["stages"][current_stage]:
                self.metadata["stages"][current_stage].remove(version)

        # Add to new stage
        if stage not in self.metadata["stages"]:
            self.metadata["stages"][stage] = []
        if version not in self.metadata["stages"][stage]:
            self.metadata["stages"][stage].append(version)

        # Update version record
        version_record["stage"] = stage
        version_record["promoted_at"] = datetime.now().isoformat()

        self._save_metadata()

        return True

    def list_versions(
        self,
        stage: Optional[str] = None,
    ) -> pd.DataFrame:
        """List all model versions.

        Args:
            stage: Filter by stage ("development", "staging", "production") (optional)

        Returns:
            DataFrame with version information

        Raises:
            ValueError: If ``stage`` is provided and is not one of the allowed stages.
        """
        versions = self.metadata["versions"]

        if stage is not None:
            _validate_stage(stage)
            versions = [v for v in versions if v["stage"] == stage]

        if not versions:
            return pd.DataFrame()

        # Convert to DataFrame
        data = []
        for v in versions:
            row = {
                "version": v["version"],
                "stage": v["stage"],
                "registered_at": v["registered_at"],
            }
            # Add metrics
            for metric, value in v.get("metrics", {}).items():
                row[f"metric_{metric}"] = value

            data.append(row)

        return pd.DataFrame(data)

    def compare_models(
        self,
        version1: str,
        version2: str,
    ) -> Dict[str, Any]:
        """Compare two model versions.

        Args:
            version1: First version
            version2: Second version

        Returns:
            Comparison dictionary
        """
        model1 = self.get_model(version=version1)
        model2 = self.get_model(version=version2)

        if not model1 or not model2:
            return {}

        comparison: Dict[str, Any] = {
            "version1": version1,
            "version2": version2,
            "metrics_comparison": {},
        }

        # Compare metrics
        metrics1 = model1.get("metrics", {})
        metrics2 = model2.get("metrics", {})

        all_metrics = set(metrics1.keys()) | set(metrics2.keys())

        for metric in all_metrics:
            val1 = metrics1.get(metric)
            val2 = metrics2.get(metric)
            comparable = all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in (val1, val2)
            )
            diff = val2 - val1 if comparable else None

            comparison["metrics_comparison"][metric] = {
                "version1": val1,
                "version2": val2,
                "diff": diff,
                "pct_change": diff / abs(val1) * 100 if diff is not None and val1 != 0 else None,
            }

        return comparison

    def delete_version(
        self,
        version: str,
    ) -> bool:
        """Delete a model version.

        Args:
            version: Version to delete

        Returns:
            True if successful, False otherwise
        """
        # Find version
        version_record = None
        version_index = None
        for i, v in enumerate(self.metadata["versions"]):
            if v["version"] == version:
                version_record = v
                version_index = i
                break

        if not version_record:
            return False

        # Don't delete if in production
        if version_record["stage"] == "production":
            raise ValueError("Cannot delete production model")

        # Delete files
        version_dir = self.model_dir / version
        if version_dir.exists():
            shutil.rmtree(version_dir)

        # Remove from metadata
        self.metadata["versions"].pop(version_index)

        # Remove from stage
        stage = version_record["stage"]
        if stage in self.metadata["stages"]:
            if version in self.metadata["stages"][stage]:
                self.metadata["stages"][stage].remove(version)

        self._save_metadata()

        return True

    def generate_report(self) -> str:
        """Generate model registry report.

        Returns:
            Formatted report text
        """
        sections = []

        sections.append("# Model Registry Report\n")

        # Overview
        sections.append("## Overview\n")
        sections.append(f"**Model Name:** {self.model_name}")
        sections.append(f"**Total Versions:** {len(self.metadata['versions'])}\n")

        # Stages
        sections.append("## Models by Stage\n")
        for stage, versions in self.metadata["stages"].items():
            sections.append(f"**{stage.capitalize()}:** {len(versions)} version(s)")
            if versions:
                sections.append(f"  Latest: {versions[-1]}")
        sections.append("")

        # Recent versions
        sections.append("## Recent Versions\n")
        recent_versions = self.metadata["versions"][-5:]
        for v in recent_versions:
            sections.append(f"### {v['version']}\n")
            sections.append(f"**Stage:** {v['stage']}")
            sections.append(f"**Registered:** {v['registered_at']}\n")

            if v.get("metrics"):
                sections.append("**Metrics:**")
                for metric, value in v["metrics"].items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        formatted = f"{value:.4f}"
                    else:
                        formatted = str(value)
                    sections.append(f"- {metric}: {formatted}")
                sections.append("")

        return "\n".join(sections)
