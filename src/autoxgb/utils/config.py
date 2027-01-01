"""Configuration management using Pydantic."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """
    Application configuration with validation.

    Can be loaded from:
    - Environment variables (prefixed with AUTOXGB_)
    - .env files
    - YAML or JSON files
    - Direct instantiation
    """

    model_config = SettingsConfigDict(
        env_prefix="AUTOXGB_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # General settings
    random_seed: int = Field(default=42, description="Global random seed")
    n_jobs: int = Field(default=-1, description="Number of parallel jobs (-1 for all cores)")
    verbose: bool = Field(default=True, description="Enable verbose output")

    # Training settings
    default_n_trials: int = Field(default=100, ge=1, description="Default Optuna trials")
    default_test_size: float = Field(default=0.2, gt=0, lt=1, description="Default test set size")
    early_stopping_rounds: int = Field(default=50, ge=1, description="Early stopping rounds")

    # Output settings
    output_dir: Path = Field(
        default=Path("./autoxgb_output"), description="Default output directory"
    )
    save_predictions: bool = Field(default=True, description="Save predictions to file")
    save_shap: bool = Field(default=True, description="Save SHAP analysis")

    # Advanced settings
    optuna_storage: Optional[str] = Field(default=None, description="Optuna storage URL")
    mlflow_tracking_uri: Optional[str] = Field(default=None, description="MLflow tracking URI")
    enable_mlflow: bool = Field(default=False, description="Enable MLflow logging")

    def __init__(self, **kwargs: Any) -> None:
        """Initialize configuration with optional overrides."""
        super().__init__(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create configuration from dictionary."""
        return cls(**config_dict)

    @classmethod
    def from_file(cls, config_path: Path) -> "Config":
        """
        Load configuration from a YAML or JSON mapping.

        A null document uses the default settings.

        Args:
            config_path: Path to config file (.yaml, .yml, or .json)

        Returns:
            Config instance

        Raises:
            ValueError: If the format is unsupported or the settings are not a mapping
            FileNotFoundError: If file doesn't exist
        """
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        suffix = config_path.suffix.lower()

        if suffix == ".json":
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        elif suffix in (".yaml", ".yml"):
            data = cls._load_yaml(config_path)
        else:
            raise ValueError(f"Unsupported config file format: {suffix}. Use .json, .yaml, or .yml")

        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError(
                f"Config file {config_path} must contain a mapping of settings, "
                f"got {type(data).__name__}"
            )
        return cls.from_dict(data)

    @staticmethod
    def _load_yaml(path: Path) -> Any:
        """Read the contents of a YAML config file."""
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required to load YAML config files. Install with: pip install pyyaml"
            )

        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def save(self, path: Path, format: str | None = None) -> None:
        """
        Save configuration to file.

        When ``format`` is not given, the format is chosen from the file suffix
        the same way ``from_file`` chooses it: ``.json`` writes JSON and
        ``.yaml`` or ``.yml`` writes YAML. Any other suffix raises ``ValueError``.

        Args:
            path: Output file path
            format: Output format ("json" or "yaml"; "yml" is accepted as an
                alias for "yaml"). Defaults to the suffix of ``path``.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = self.model_dump(mode="json")

        if format is None:
            suffix = path.suffix.lower()
            if suffix == ".json":
                format = "json"
            elif suffix in (".yaml", ".yml"):
                format = "yaml"
            else:
                raise ValueError(
                    f"Unsupported config file format: {suffix}. Use .json, .yaml, or .yml"
                )
        elif format == "yml":
            format = "yaml"

        if format == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
        elif format == "yaml":
            try:
                import yaml
            except ImportError:
                raise ImportError(
                    "PyYAML is required to save YAML config files. Install with: pip install pyyaml"
                )

            with open(path, "w", encoding="utf-8") as f:
                yaml.dump(data, f, default_flow_style=False)
        else:
            raise ValueError(f"Unsupported format: {format}. Use 'json' or 'yaml'")
