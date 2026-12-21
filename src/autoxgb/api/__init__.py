"""AutoXGBoost API server for Studio UI."""

from .server import create_app


def __getattr__(name: str):
    if name == "app":
        from .server import get_app

        return get_app()
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = ["app", "create_app"]
