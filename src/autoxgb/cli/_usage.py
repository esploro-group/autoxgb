"""Usage errors as JSON, shared by the commands that have ``--json``."""

import json
from typing import TYPE_CHECKING, Any

import typer
from typer.core import TyperCommand

# Typer now raises its vendored Click exceptions rather than standalone Click's.
if TYPE_CHECKING or hasattr(typer, "_click"):
    from typer._click.core import Context
    from typer._click.exceptions import UsageError
else:
    from click import Context, UsageError


class _JsonUsageCommand(TyperCommand):
    """Return a machine-readable usage failure for a selected JSON command."""

    failure: dict[str, Any] = {}  # Fields to put before "error".

    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        option_end = args.index("--") if "--" in args else len(args)
        json_requested = "--json" in args[:option_end]
        try:
            return super().parse_args(ctx, args)
        except UsageError as error:
            if not json_requested or ctx.resilient_parsing:
                raise
            message = error.format_message()
            typer.echo(message, err=True)
            payload = {**self.failure, "error": {"code": "usage_error", "message": message}}
            typer.echo(json.dumps(payload))
            raise typer.Exit(code=2) from error
