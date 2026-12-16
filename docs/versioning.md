# Versioning and compatibility

AutoXGBoost follows Semantic Versioning. The project is still on 0.x. The
interfaces listed below have an explicit deprecation policy even before 1.0.

## Public interfaces before 1.0

| Surface | Covered by the deprecation policy |
| --- | --- |
| Python | Names exported through `autoxgb.__all__` and the `autoxgb.sklearn` estimators |
| CLI | Commands and options in the [CLI reference](cli-reference.md) |
| MCP | Tool names and arguments in the [MCP reference](mcp.md) |

The Studio `/api/*` routes are internal to Studio. Underscore-prefixed
modules and undocumented trainer `validation_info` keys are also internal.
The saved-model file format is not a stable interchange format: the
compatibility commitment is limited to `save` and `load` within a minor
release. See [#18](https://github.com/esploro-group/autoxgb/issues/18) for
the planned rename; it does not change which interfaces are covered today.

## Deprecations

Before making a breaking change to a covered interface, keep the old
interface available and warn for at least one minor release. Use
`DeprecationWarning` for Python or a CLI warning for CLI changes. Record
the deprecation in the `Deprecated` section of
[`CHANGELOG.md`](../CHANGELOG.md) and document the replacement when there
is one.

## What CI tests

The table describes the [CI workflow](../.github/workflows/ci.yml), not
every compatible runtime or dependency combination.

| Surface | CI coverage |
| --- | --- |
| Python | Python 3.12 and 3.13 on Ubuntu: all extras, test suite and CLI smoke tests |
| Distribution | Python 3.12 on Ubuntu: package build and Twine check |
| Studio UI | Node.js 22 on Ubuntu: type-check and build |

The dependency bounds in [`pyproject.toml`](../pyproject.toml) are install
requirements. CI does not independently exercise all dependency bounds
or both MCP SDK major versions. See the [security policy](../SECURITY.md#supported-versions)
for supported releases.
