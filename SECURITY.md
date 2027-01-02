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

## Supply chain checks and verifying a release

The dependency audit workflow runs on pushes to `main`, on pull requests and
weekly. It audits the locked Python dependencies with `pip-audit`, audits the
Studio production dependencies with `npm audit`, and uploads a CycloneDX SBOM
for the Python package with its `all` extra and one for the Studio UI as
workflow artifacts named `python-sbom` and `studio-sbom`.

Accepted advisories live in `.github/pip-audit-ignore.txt`. Each entry carries
a reason and an expiry date, and an entry stops applying on that date. Studio
npm entries use the GHSA id from `npm audit` with an `npm:` prefix. Anything
high or critical that is not accepted and in date fails the workflow.

Release builds on a version tag create a GitHub build provenance attestation
for the sdist and the wheel, alongside the PEP 740 attestations made during
PyPI trusted publishing. This targets SLSA Build Level 2. Verify a downloaded
release file before installing it:

```bash
gh attestation verify autoxgboost-*.whl -R esploro-group/autoxgb
gh attestation verify autoxgboost-*.tar.gz -R esploro-group/autoxgb
```

A passing check binds the file digest to a build from this repository and its
release workflow. It does not by itself say the code is safe to run.

## Things to know when deploying

See [data handling](docs/data-handling.md) for storage, deletion and optional network integrations.
The [threat model](docs/threat-model.md) lists the trust boundaries of the Studio API and
the MCP server by STRIDE category, the code and tests behind each mitigation, and the open gaps.

| Area | What to know |
| --- | --- |
| **Default model format** | By default, `AutoXGBTrainer.load()` and the Studio API unpickle model files, and unpickling can execute code. Only load models you trained yourself or got from a trusted source. The MCP server loads models only by id from its own workspace directory, never from a path supplied by the client. |
| **MCP server file access** | The MCP tools read CSV/Parquet files at paths the client supplies, with the permissions of the user running the server. Set `AUTOXGB_ALLOWED_DIRS` (colon-separated on Linux/macOS) to restrict reads to specific directories. |
| **MCP over HTTP** | `autoxgb mcp --transport streamable-http` binds to `127.0.0.1` by default and has **no authentication** unless you configure tokens (see [Optional token authentication](#optional-token-authentication)). With tokens, every request needs `Authorization: Bearer`; read-only tools need `read`, all other tools `train`. Do not expose it on a network interface without tokens or an authenticating reverse proxy. |
| **Studio API** | `autoxgb serve` binds to `127.0.0.1` by default and has no authentication unless you configure tokens (see below). It refuses browser requests from origins other than the Studio's (`http://localhost:3000`, `http://127.0.0.1:3000`; change with `--cors-origin`) and, on loopback, `Host` headers other than `localhost`, `127.0.0.1` and `::1` (DNS rebinding); these checks stay on when tokens are used. Without tokens it is a single-user, local tool. Uploaded datasets and models are stored unencrypted under `--data-dir`. |
| **Non-loopback bind** | `autoxgb serve --host 0.0.0.0` or `autoxgb mcp --transport streamable-http --host 0.0.0.0` without tokens logs a warning at start-up. Pass `--insecure-no-auth` only if something else (a proxy, a firewall) controls access. |
| **Data in issues** | Never attach real customer, borrower or proprietary market data to issues or pull requests. |

## Optional token authentication

The Studio API and the MCP HTTP transports can require bearer tokens. It is off by
default; local single-user use needs no setup.

1. Create a token for each person or service. The token is printed once (to stderr);
   only its SHA-256 hash goes in the file:

   ```bash
   autoxgb hash-token --name alice --scope train >> tokens.toml
   ```

   ```toml
   [[tokens]]
   name = "alice"
   sha256 = "<64 hex characters>"
   scopes = ["train"]
   ```

2. Start the server with the file: `autoxgb serve --tokens-file tokens.toml` or
   `AUTOXGB_API_TOKENS_FILE=tokens.toml autoxgb mcp --transport streamable-http`.
   Tokens can also be given inline as `AUTOXGB_API_TOKENS="name:sha256:scope,scope;..."`.
   A malformed file stops the server from starting.

3. Clients send `Authorization: Bearer <token>`. A missing or unknown token gets
   `401`; a token without the route's scope gets `403`.

| Scope | Studio API | MCP tools |
| --- | --- | --- |
| `read` | `GET` routes, `POST /api/models/{id}/predict` | read-only tools plus scoring/explanation tools (`list_models`, `predict`, `explain_model`, `adverse_action_reasons`, ...; the scoring tools declare `readOnlyHint: false` because governed models record `holdout_scored` audit entries, but remain callable with `read`) |
| `train` | `read`, plus uploads, training, cancelling, reports | every other tool (`train_model`, `cancel_job`, `compare_models`, `check_stability`, `generate_model_card`, ...) |
| `admin` | `train`, plus every `DELETE`, `PATCH /api/models/{id}/active` and `GET /api/models/{id}/download` (a pickle) | same as `train` |

`admin` includes `train`, and `train` includes `read`. `/health` stays public for
liveness probes. Tokens are hashed on arrival and compared in constant time; tokens and
hashes are never logged. The Studio UI sends the token stored in the browser under
`localStorage['autoxgb.apiToken']`.

### Single sign-on through a reverse proxy

AutoXGBoost does not validate OIDC or SAML itself. To use your identity provider, put an
authenticating proxy such as [oauth2-proxy](https://oauth2-proxy.github.io/oauth2-proxy/)
in front of the API:

- Bind the API to loopback (`--host 127.0.0.1`, the default) on the proxy's host, or to a
  private interface that only the proxy can reach (firewall or network policy). The proxy
  is then the only client.
- The API trusts only the `Authorization: Bearer` header. Give the proxy a service token
  with the scope your users need and have it set that header on every upstream request,
  replacing whatever the browser sent so users cannot pick their own scope. A common
  setup is nginx with `auth_request` to oauth2-proxy:

  ```nginx
  location / {
      auth_request /oauth2/auth;
      proxy_set_header Authorization "Bearer <service token>";
      proxy_pass http://127.0.0.1:8000;
  }
  ```

- Identity headers such as `X-Forwarded-User` are not read by the API; use the proxy's
  logs for per-user audit, or run separate proxies with separate tokens per role.
