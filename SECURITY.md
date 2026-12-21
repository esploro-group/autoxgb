# Security policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security problems.
Email **hello@esploro.group** with:

- a description of the issue and its impact,
- steps to reproduce (synthetic data only, please),
- the AutoXGBoost version or commit you tested.

We aim to acknowledge reports within 5 business days, agree a scope within 10,
and ship a fix or mitigation for high-severity issues within 30 days.
Coordinated disclosure is preferred; we will credit you unless you ask us not to.

## Supported versions

AutoXGBoost is pre-1.0. Security fixes land on `main` and in the next release.

| Version | Supported |
| --- | --- |
| Latest 0.x minor | Yes |
| Older 0.x minors | No backports |

See the [versioning policy](docs/versioning.md) for compatibility and deprecations.

## Checking a saved model

Only load models from sources you trust. Keep the companion files beside the
model when copying it. A SHA-256 digest detects accidental changes. Anyone
who can replace both files can also replace the digest.

To authenticate files shared between trusted systems, set the same non-empty
`AUTOXGB_MODEL_SIGNING_KEY` in the training and loading environments. Keep it
separate from the artefacts. Saving writes a `.sig` containing an HMAC-SHA256
over the model bytes. Loading checks it before deserialisation. A missing
signature fails with a key configured. For a trusted unsigned legacy model,
`AutoXGBTrainer.load(path, verify=False)` allows a missing signature with a warning.
A mismatch still fails. Without a key, loading checks the `.sha256` digest
and warns if it is missing. A digest alone cannot establish who wrote the file.

### Choosing a format

The Python trainer defaults to pickle for compatibility. Use the default
only for trusted files, including calibrated models and temporal forecasters.
For uncalibrated tabular models, use [the native option](docs/quickstart.md#save-a-tabular-model-without-pickle)
to avoid unpickling. Select `format="native"` on both save and load.
File extensions do not select the loader.

The native model contains the SHA-256 digest of the exact JSON companion
bytes. The existing model checks cover the booster, including that digest.
Editing or swapping the JSON causes loading to fail. The digest alone does
not authenticate the pair. Keep using a trusted source and verify signatures
when sharing models. Native loading still parses model data in XGBoost.

## Things to know when deploying

See [data handling](docs/data-handling.md) for storage, deletion and optional network integrations.

| Area | What to know |
| --- | --- |
| **Default model format** | By default, `AutoXGBTrainer.load()` and the Studio API unpickle model files, and unpickling can execute code. Only load models you trained yourself or got from a trusted source. The MCP server loads models only by id from its own workspace directory, never from a path supplied by the client. |
| **MCP server file access** | The MCP tools read CSV/Parquet files at paths the client supplies, with the permissions of the user running the server. Set `AUTOXGB_ALLOWED_DIRS` (colon-separated on Linux/macOS) to restrict reads to specific directories. |
| **MCP over HTTP** | `autoxgb mcp --transport streamable-http` binds to `127.0.0.1` by default and has **no authentication**. Do not expose it on a network interface without an authenticating reverse proxy. |
| **Studio API** | `autoxgb serve` binds to `127.0.0.1` by default and has no authentication. It refuses browser requests from origins other than the Studio's (`http://localhost:3000`, `http://127.0.0.1:3000`; change with `--cors-origin`) and, on loopback, `Host` headers other than `localhost`, `127.0.0.1` and `::1` (DNS rebinding). It is a single-user, local tool. Put it behind an authenticating proxy before sharing it. Uploaded datasets and models are stored unencrypted under `--data-dir`. |
| **Data in issues** | Never attach real customer, borrower or proprietary market data to issues or pull requests. |
