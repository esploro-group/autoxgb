# Threat model: Studio API and MCP server

This page describes how AutoXGBoost can be attacked when you run the Studio
API or the MCP server, and what the code does about it. It uses
[STRIDE](https://learn.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats):
spoofing, tampering, repudiation, information disclosure, denial of service
and elevation of privilege.

It is written from the code on `main`. Every mitigation links to the code that
implements it and the test that checks it. Where the code has no mitigation,
the row says **Gap**, gives its tracking issue if there is one, and
otherwise says **untracked**. To report a problem, see [SECURITY.md](../SECURITY.md).

Check that the mitigations below still hold with:

```bash
OMP_NUM_THREADS=1 uv run pytest tests/api tests/mcp tests/unit/test_model_files.py \
  tests/unit/test_native_model.py tests/unit/test_governed_scoring.py \
  tests/unit/test_governance.py tests/unit/test_local_storage_keys.py -q
```

## What is covered

| Deployment | Entry point | Who can call it |
| --- | --- | --- |
| **Studio on a workstation** | `autoxgb serve` ([`run_server`](../src/autoxgb/api/server.py#L978)), FastAPI on `127.0.0.1:8000`, used by the Studio UI in a browser | Local processes, and web pages open in the user's browser (limited by the origin checks below). With `--host 0.0.0.0`, anything on the network. |
| **MCP over stdio** | `autoxgb mcp` ([`_run_stdio`](../src/autoxgb/mcp_server.py#L473)) and `python -m autoxgb.governance.mcp` | Only the MCP client that launched the process, and whatever model or prompt drives that client. |
| **MCP over HTTP** | `autoxgb mcp --transport streamable-http` ([`http_app`](../src/autoxgb/mcp_server.py#L509)) on `127.0.0.1:8765` | Any process that can reach the port. With `--host 0.0.0.0`, anything on the network. |

Also covered, because these entry points reach them: the job runner
([`_jobs.py`](../src/autoxgb/_jobs.py)), the FastWorker tasks
([`workers/tasks.py`](../src/autoxgb/workers/tasks.py)), model files and their
integrity files ([`_model_files.py`](../src/autoxgb/_model_files.py)), and the
governed holdout seal ([`governance/`](../src/autoxgb/governance)).

Not covered: the Python API and CLI used directly by the person who runs
them (they act with that person's own permissions), the hosting of the Studio
UI bundle, and the dependency supply chain (see
[SECURITY.md](../SECURITY.md#supply-chain-checks)).

## Data flow

```mermaid
flowchart LR
    subgraph Browser["Browser (TB1)"]
        UI["Studio UI<br/>token in localStorage"]
        Other["Other web pages"]
    end
    subgraph Host["User's machine or server"]
        API["Studio API<br/>autoxgb serve"]
        Runner["JobRunner<br/>spawned training process"]
        DB[("SQLite<br/>autoxgb.db")]
        DataDir[("--data-dir<br/>datasets/ models/ pipelines/")]
        MCP["MCP server<br/>autoxgb mcp"]
        MCPJobs["JobRunner<br/>jobs.db"]
        WS[("Workspace AUTOXGB_HOME<br/>models/ experiments/ ledgers")]
        Files[("User files<br/>CSV / Parquet / reason codes")]
        FW["FastWorker tasks<br/>(optional)"]
    end
    subgraph Agent["MCP client (TB3)"]
        LLM["Agent / LLM<br/>reads tool output"]
    end
    S3[("S3 bucket<br/>(optional)")]
    MLflow[("MLflow tracking<br/>(optional)")]

    UI -- "HTTP + Bearer (TB2)" --> API
    Other -. "blocked by Origin / Host checks" .-> API
    API --> DB
    API --> DataDir
    API --> Runner
    Runner --> DB
    Runner --> DataDir
    LLM -- "stdio or HTTP + Bearer (TB4)" --> MCP
    MCP -- "reads paths the client names (TB5)" --> Files
    MCP --> MCPJobs
    MCP --> WS
    MCPJobs --> WS
    FW -- "any path in task arguments" --> Files
    FW --> DataDir
    DataDir -. "unpickle on load (TB6)" .-> API
    WS -. "unpickle on load (TB6)" .-> MCP
    Pipelines["PipelineEngine<br/>(Python API)"] -- "boto3 (TB7)" --> S3
    Py["log_to_mlflow<br/>(Python API)"] -- "(TB7)" --> MLflow
```

### Trust boundaries

| Id | Boundary | What crosses it |
| --- | --- | --- |
| TB1 | Other browser tabs to the Studio API | Cross-site requests and DNS-rebinding pages aimed at `127.0.0.1` |
| TB2 | Network or local clients to the Studio API | HTTP requests, uploaded files, prediction records, bearer tokens |
| TB3 | Data and prompts to the agent | Column names, category values and file contents that reach the model's context through tool results |
| TB4 | MCP client to the MCP server | JSON-RPC tool calls with file paths, model ids and inline records |
| TB5 | MCP server to the file system | Reads of CSV, Parquet and reason-code files at client-supplied paths |
| TB6 | Model files on disk to the Python process | Pickle deserialisation, which can run code |
| TB7 | AutoXGBoost to optional remote services | Model files, data and metrics sent to S3 or MLflow by explicit Python calls |

### Assets

| Asset | Where it lives |
| --- | --- |
| Training and scoring data, often personal or confidential financial data | `--data-dir/datasets/`, user files read by MCP, the governed experiment cache under `AUTOXGB_HOME/experiments/` |
| Model files (pickle by default) and their `.sha256` / `.sig` files | `--data-dir/models/`, `AUTOXGB_HOME/models/<id>/` |
| The sealed out-of-time holdout of a governed experiment | Rows of the experiment's data file; the seal state lives in `ledger.jsonl` |
| Experiment ledgers (fit and trial counts, unseal record) | `AUTOXGB_HOME/experiments/<id>/ledger.jsonl` |
| Bearer tokens and the model signing key | Token hashes in `AUTOXGB_API_TOKENS_FILE` or `AUTOXGB_API_TOKENS`; the key in `AUTOXGB_MODEL_SIGNING_KEY`; the raw token in the browser's `localStorage` |
| Compute (CPU, memory, disk) | The host running the server and its spawned training processes |

## Spoofing

| Threat | Where | Existing mitigation (code, test) | Residual risk |
| --- | --- | --- | --- |
| A web page the user has open calls the local Studio API as if it were the Studio UI (cross-site request, including "simple" form posts CORS does not block) | TB1, [`server.py#L105-L117`](../src/autoxgb/api/server.py#L105) | `LocalOriginGuard` refuses any `Origin` not on the allow-list or the API's own origin, before routing ([`security.py#L105`](../src/autoxgb/api/security.py#L105)). A `*` origin is refused ([`security.py#L55`](../src/autoxgb/api/security.py#L55)). CORS runs with `allow_credentials=False`. Tests: `test_other_origin_simple_post_is_refused_before_it_runs`, `test_opaque_null_origin_is_refused`, `test_wildcard_and_malformed_origins_are_rejected` in [`test_cross_origin.py`](../tests/api/test_cross_origin.py). | Any origin added with `--cors-origin` is fully trusted. |
| A DNS-rebinding page reaches `127.0.0.1` under a hostname it controls | TB1, [`security.py#L128`](../src/autoxgb/api/security.py#L128) | On loopback, the `Host` header must be `localhost`, `127.0.0.1` or `::1`. Test: `test_host_header_check_blocks_dns_rebinding`. Stays on with tokens: `test_origin_and_host_guards_still_apply_with_auth` in [`test_auth.py`](../tests/api/test_auth.py). MCP HTTP keeps the SDK's own Host check: `test_host_check_kept_with_auth` in [`test_mcp_auth.py`](../tests/mcp/test_mcp_auth.py). | A non-loopback bind turns the Host check off unless `AUTOXGB_ALLOWED_HOSTS` is set ([`server.py#L1004`](../src/autoxgb/api/server.py#L1004)). |
| A caller on the network pretends to be an authorised user | TB2, TB4 | Optional bearer tokens. Only SHA-256 hashes are stored, and every entry is compared in constant time ([`auth.py#L125`](../src/autoxgb/api/auth.py#L125)). A malformed token file stops start-up ([`auth.py#L164`](../src/autoxgb/api/auth.py#L164)). Tests: `test_missing_or_invalid_token_is_401`, `test_every_route_but_health_needs_a_token`, `test_bad_tokens_file_is_refused` in `test_auth.py`; `test_auth_on` in `test_mcp_auth.py`. | **Gap (untracked):** authentication is off by default, and a non-loopback bind without tokens only logs a warning ([`server.py#L996`](../src/autoxgb/api/server.py#L996), [`mcp_server.py#L547`](../src/autoxgb/mcp_server.py#L547); test `test_non_loopback_without_tokens_warns`). AutoXGBoost serves plain HTTP, so tokens cross the network in clear text unless a TLS proxy sits in front. Tokens do not expire and cannot be revoked without a restart. |
| A stolen Studio token is reused | Browser `localStorage['autoxgb.apiToken']` ([`api.ts`](../studio-ui/dashboard/src/services/api.ts)) | The one place the UI writes server text as HTML, the model card, escapes it before formatting (`renderMarkdown` in [`Experiments.vue`](../studio-ui/dashboard/src/views/Experiments.vue)), which limits script injection through dataset or column names. No test covers this. | Any script that runs in the Studio origin can read the token. There is no Content-Security-Policy. |
| A model file is swapped for one an attacker wrote | TB6, [`_model_files.py#L22`](../src/autoxgb/_model_files.py#L22) | With `AUTOXGB_MODEL_SIGNING_KEY` set, saving writes an HMAC-SHA256 `.sig`, and loading checks it before unpickling; a missing `.sig` fails unless `verify=False`. Tests: `test_mismatch_stops_before_loading`, `test_legacy_without_signature_requires_opt_in_with_key`, `test_legacy_option_still_checks_present_signature` in [`test_model_files.py`](../tests/unit/test_model_files.py); `test_native_checks_signing_key` in [`test_native_model.py`](../tests/unit/test_native_model.py). | Without a key, only the `.sha256` digest is checked, and anyone who can replace the model can replace the digest. A missing digest only warns ([`_model_files.py#L38`](../src/autoxgb/_model_files.py#L38)). The key sits in the server's environment, next to the files it protects. |
| Over stdio, a different process pretends to be the MCP client | TB4 | stdin and stdout belong to the launching client. The server moves stdin aside so spawned training processes cannot read the protocol ([`mcp_server.py#L485`](../src/autoxgb/mcp_server.py#L485)). | The client is trusted completely: stdio has no scopes, and every tool is available. |

## Tampering

| Threat | Where | Existing mitigation (code, test) | Residual risk |
| --- | --- | --- | --- |
| SQL injection through names, columns or ids sent to the Studio API | TB2, [`server.py`](../src/autoxgb/api/server.py) | Every query uses `?` parameters; ids are typed `int` by FastAPI. | None found in the Studio routes. |
| Path traversal through a model id, experiment id, pipeline id or storage key | TB4 | MCP model ids with `/`, `\` or a leading `.` are refused ([`workspace.py#L458`](../src/autoxgb/workspace.py#L458); `test_full_tool_flow` calls `get_model("../etc")` in [`test_mcp_server.py`](../tests/mcp/test_mcp_server.py)). Experiment ids must match `^[A-Za-z0-9_-]+$` ([`experiment.py#L50`](../src/autoxgb/governance/experiment.py#L50)). Pipeline ids are checked ([`pipelines/engine.py#L34`](../src/autoxgb/pipelines/engine.py#L34); [`test_pipeline_engine_ids.py`](../tests/unit/test_pipeline_engine_ids.py)). Local storage keys must stay under the base path ([`storage/local.py#L43`](../src/autoxgb/storage/local.py#L43); [`test_local_storage_keys.py`](../tests/unit/test_local_storage_keys.py)). Studio file paths come from database rows the server wrote itself, never from the request. | None found for ids. |
| A governed experiment's data file is changed after the holdout was declared, to move rows in or out of the sealed window | TB5, [`experiment.py#L389`](../src/autoxgb/governance/experiment.py#L389) | Each load compares a content hash with the one recorded at `start_experiment` and refuses with `DATA_CHANGED`. Test: `test_fit_refuses_changed_data_and_reserved_arguments` in [`test_governance.py`](../tests/unit/test_governance.py). | — |
| The ledger is edited to hide fits or an unseal | `ledger.jsonl`, [`ledger.py#L141`](../src/autoxgb/governance/ledger.py#L141) | Each entry carries the SHA-256 of the previous one; `verify()` reports edits and deleted lines, and reports show `ledger_intact`. Tests: `test_ledger_verify_detects_edits_and_deletions` in `test_governance.py`; `test_list_governed_experiments_ledger_intact` in [`test_governed_mcp.py`](../tests/mcp/test_governed_mcp.py). | The chain is not a signature. Anyone who can write the file can rebuild it, or delete the whole experiment. Tracked in #77. |
| A native model's JSON companion is swapped | [`training/native.py#L72`](../src/autoxgb/training/native.py#L72) | The booster stores the SHA-256 of the exact companion bytes, and load fails on a mismatch. Test: `test_native_rejects_unpaired_files` in `test_native_model.py`. | Only for `format="native"`, which the Studio and MCP servers do not use (see Elevation of privilege). |
| A prompt-injected agent calls write tools it was not asked to call | TB3, tool annotations at [`mcp_server.py#L73`](../src/autoxgb/mcp_server.py#L73) | Tools carry `readOnlyHint`, so clients can ask for approval before write tools. Over HTTP with tokens, a `read` token cannot call any write tool except the three scoring tools ([`auth.py#L378`](../src/autoxgb/api/auth.py#L378); an unknown tool needs `train`). Tests: `test_auth_on` in `test_mcp_auth.py`; `test_tool_annotations_mark_scoring_tools_as_writes` in `test_mcp_server.py`. The MCP server has no delete tool. | Over stdio, or with a `train` token, an injected agent can start training, overwrite saved comparison and stability evidence, write model cards, and call `unseal_holdout`, which spends the single clean test for good. The agent chooses the `reason` recorded in the ledger. |

## Repudiation

| Threat | Where | Existing mitigation (code, test) | Residual risk |
| --- | --- | --- | --- |
| A user denies starting training, deleting a dataset or changing the active model | TB2, [`observability.py#L80`](../src/autoxgb/api/observability.py#L80) | Each request is logged with method, route template, status, time and a request id. Test: `test_request_ids_and_json_logs` in [`test_observability.py`](../tests/api/test_observability.py). | **Gap (#77):** the log has no principal. The authenticated token name is put in the request state ([`auth.py#L268`](../src/autoxgb/api/auth.py#L268)) but never logged or stored. Logs go to stderr and are not tamper-evident. |
| An agent or user denies calling an MCP tool | TB4, [`mcp_server.py#L121`](../src/autoxgb/mcp_server.py#L121) | Each tool call is logged by name with a request id, without arguments. Test: `test_tool_and_job_logs_exclude_arguments` in `test_mcp_server.py`. | **Gap (#77):** no caller identity, and nothing is kept beyond the log stream. |
| Someone denies unsealing a holdout or scoring sealed rows | [`holdout.py#L201`](../src/autoxgb/governance/holdout.py#L201), [`experiment.py#L815`](../src/autoxgb/governance/experiment.py#L815) | The unseal is a ledger entry with the model id, the reason and the OOT metrics. Later scoring of the window is recorded as `holdout_evaluated` or `holdout_scored`. Tests: `test_sealed_holdout_blocks_until_a_single_unseal` in `test_governance.py`; `test_unlabelled_scoring_of_sealed_rows_is_allowed_and_recorded` in [`test_governed_scoring.py`](../tests/unit/test_governed_scoring.py). | The ledger records what happened, not who did it. |

## Information disclosure

| Threat | Where | Existing mitigation (code, test) | Residual risk |
| --- | --- | --- | --- |
| An MCP client steers the server into reading files outside the intended data folders | TB5, [`workspace.py#L110`](../src/autoxgb/workspace.py#L110) | `resolve_data_path` resolves the path, following symlinks, and enforces `AUTOXGB_ALLOWED_DIRS` before checking that the file exists. Only `.csv`, `.parquet` and `.pq` are read. Test: `test_allowed_dirs` in `test_mcp_server.py`. | **Gap (untracked):** the allow-list is empty by default ([`workspace.py#L103`](../src/autoxgb/workspace.py#L103)), so any CSV or Parquet file the user can read is readable, and error messages tell whether a path exists. |
| `adverse_action_reasons(codes=...)` reads a reason-code table outside `AUTOXGB_ALLOWED_DIRS` | TB5, [`mcp_server.py#L416`](../src/autoxgb/mcp_server.py#L416), [`reason_codes.py#L57`](../src/autoxgb/explainability/reason_codes.py#L57) | None. `codes` goes straight to `Path(codes).read_bytes()` without `resolve_data_path`. | **Gap (untracked):** any `.csv`, `.yaml` or `.yml` file the user can read is opened, and "not found" errors tell whether a path exists, even with an allow-list set. |
| Logs leak tokens, data or tool arguments | [`observability.py`](../src/autoxgb/api/observability.py), [`mcp_server.py#L121`](../src/autoxgb/mcp_server.py#L121) | Tokens and hashes never reach logs or `repr` ([`auth.py#L83`](../src/autoxgb/api/auth.py#L83)). Request logs use route templates, not raw paths or queries; uvicorn's access log is off ([`server.py#L1016`](../src/autoxgb/api/server.py#L1016)). Tests: `test_tokens_are_not_logged` in `test_auth.py`; `test_tool_and_job_logs_exclude_arguments` in `test_mcp_server.py`. | Error text returned to clients can carry absolute paths and column names (for example a failed job's message). |
| A `read` token downloads a model file, which can contain training data values in its encoders | TB2, [`server.py#L789`](../src/autoxgb/api/server.py#L789) | `GET /api/models/{id}/download` needs `admin` ([`auth.py#L56`](../src/autoxgb/api/auth.py#L56)). Test: `test_route_scopes` in `test_auth.py`. | With authentication off, anyone who can call the API can download models and read every dataset preview. |
| Sealed holdout labels are used before the unseal | [`experiment.py#L754`](../src/autoxgb/governance/experiment.py#L754) | Labelled scoring of rows in the window is refused with `HOLDOUT_SEALED`. It fails closed: a missing or unparseable time column cannot hide sealed rows ([`experiment.py#L776`](../src/autoxgb/governance/experiment.py#L776)). The seal follows the model into the main MCP server and into copies matched by SHA-256 ([`workspace.py#L880`](../src/autoxgb/workspace.py#L880)). Tests: `test_compare_refuses_sealed_rows_then_records_after_unseal`, `test_benchmark_refuses_sealed_training_rows`, `test_copied_governed_model_file_stays_sealed_even_if_original_removed` in `test_governed_scoring.py`; `test_governed_model_keeps_its_seal_in_the_main_server` in `test_mcp_server.py`. | Unlabelled scoring of sealed rows is allowed and only recorded. A caller with file access can read the labels from the data file directly: the seal governs the tools, not the file. The FastWorker `batch_predict_task` does not apply the seal at all ([`tasks.py#L166`](../src/autoxgb/workers/tasks.py#L166)). |
| Data at rest is read by another local user or from a backup | `--data-dir`, `AUTOXGB_HOME` | None in code; [data handling](data-handling.md) documents what is stored. | Datasets, models and ledgers are stored unencrypted with the process's default file permissions. |

## Denial of service

| Threat | Where | Existing mitigation (code, test) | Residual risk |
| --- | --- | --- | --- |
| A very large upload fills the disk or memory | TB2, [`server.py#L266-L298`](../src/autoxgb/api/server.py#L266) | Only `.csv`, `.parquet` and `.pq` names are accepted. | **Gap (untracked):** no size limit. The whole body is copied to disk and then read fully into pandas. |
| A large prediction request exhausts memory | TB2, [`server.py#L846`](../src/autoxgb/api/server.py#L846); TB4, [`workspace.py#L555`](../src/autoxgb/workspace.py#L555) | MCP over HTTP with tokens caps the request body at 4 MiB ([`auth.py#L293`](../src/autoxgb/api/auth.py#L293)); no test covers the cap. MCP `max_rows` limits the rows returned. | **Gap (untracked):** the Studio `data` list has no row limit. MCP `predict` scores every row of the file before truncating to `max_rows` ([`workspace.py#L580`](../src/autoxgb/workspace.py#L580)). Without tokens the MCP HTTP body cap is not installed. |
| Large `n_trials` or many queued jobs hold the CPU for hours | TB2, [`server.py#L169`](../src/autoxgb/api/server.py#L169); TB4, [`mcp_server.py#L281`](../src/autoxgb/mcp_server.py#L281); [`governance/mcp.py#L174`](../src/autoxgb/governance/mcp.py#L174) | Training runs in spawned processes, one at a time by default ([`_jobs.py#L139`](../src/autoxgb/_jobs.py#L139)); jobs can be cancelled. MCP `train_model` clamps `n_trials` to 1..500 and `wait_seconds` to 300. Tests: `test_cancel_from_studio` in [`test_training_jobs.py`](../tests/api/test_training_jobs.py). | **Gap (untracked):** Studio `n_trials` has no upper bound, the job queue has no length limit ([`_jobs.py#L148`](../src/autoxgb/_jobs.py#L148)), and governed `fit` runs synchronously in the server with no cap on `n_trials`. `optuna_jobs`, `n_jobs` and `AUTOXGB_MCP_WORKERS` are not capped. |
| A malformed file crashes parsing | TB2, TB5 | Upload read errors return `400` and delete the file ([`server.py#L296`](../src/autoxgb/api/server.py#L296)). | Parsing relies on pandas and pyarrow. |

## Elevation of privilege

| Threat | Where | Existing mitigation (code, test) | Residual risk |
| --- | --- | --- | --- |
| Loading a crafted `model.pkl` runs code | TB6, [`trainer.py#L1426`](../src/autoxgb/training/trainer.py#L1426); loaded by Studio at [`server.py#L638`](../src/autoxgb/api/server.py#L638) and [`server.py#L863`](../src/autoxgb/api/server.py#L863), by MCP at [`workspace.py#L455`](../src/autoxgb/workspace.py#L455), by MLflow at [`mlflow.py#L42`](../src/autoxgb/integrations/mlflow.py#L42) | Neither server accepts a model upload. Studio loads only paths it wrote itself ([`_training.py#L132`](../src/autoxgb/api/_training.py#L132)); MCP loads only by id from its own workspace. With a signing key, the HMAC is checked before `pickle.load` (see Spoofing). A non-pickle format exists: `format="native"` ([`native.py`](../src/autoxgb/training/native.py)); `test_unknown_format_never_defaults_to_pickle` in `test_native_model.py`. | **Gap (untracked):** both servers save and load pickle ([`workspace.py#L290`](../src/autoxgb/workspace.py#L290), [`_training.py#L137`](../src/autoxgb/api/_training.py#L137)), so anyone who can write to `--data-dir/models` or `AUTOXGB_HOME/models` without the signing key can run code as the server user. `GET /api/models/{id}/download` hands out a pickle that the receiver must trust. |
| A FastWorker task unpickles any path and writes any path | [`tasks.py#L185`](../src/autoxgb/workers/tasks.py#L185), [`tasks.py#L196`](../src/autoxgb/workers/tasks.py#L196) | The client connects to `tcp://127.0.0.1:5550` ([`workers/app.py#L10`](../src/autoxgb/workers/app.py#L10)). How the FastWorker control plane authenticates callers is outside AutoXGBoost and not checked here. | **Gap (untracked):** `batch_predict_task` loads `model_path` with pickle and writes `output_data_path` with no allow-list, so anyone who can submit tasks can run code as the worker user and overwrite files. |
| A `read` or `train` token performs `admin` actions | TB2, TB4, [`auth.py#L177`](../src/autoxgb/api/auth.py#L177) | Studio: every `DELETE`, `PATCH .../active` and the download route need `admin`; other writes need `train`. MCP: each `tools/call` in a JSON-RPC batch is checked before the body reaches the SDK ([`auth.py#L327`](../src/autoxgb/api/auth.py#L327)); an unknown tool needs `train`. Tests: `test_read_token_cannot_write`, `test_destructive_routes_need_admin`, `test_route_scopes`, `test_scopes_nest` in `test_auth.py`; `test_auth_on` in `test_mcp_auth.py`. | MCP has no `admin` tools, so `admin` adds nothing there. |
| A prompt-injected agent uses the server's file access to reach data the user did not mean to share | TB3, TB5 | `AUTOXGB_ALLOWED_DIRS`, when set. | Over stdio the agent has the user's read access to CSV and Parquet files (see Information disclosure), and tool results return file contents to the model: profiles, predictions with `id_columns`, SHAP rows. |

## Open gaps

| Gap | Section | Tracking |
| --- | --- | --- |
| No principal in request or tool logs; no tamper-evident audit log | Repudiation | #77 |
| Authentication off by default; non-loopback bind without tokens only warns; no TLS | Spoofing | untracked |
| Studio upload size and prediction row count are unbounded | Denial of service | untracked |
| Studio `n_trials`, the job queue and governed `fit` are unbounded | Denial of service | untracked |
| `adverse_action_reasons(codes=...)` bypasses `AUTOXGB_ALLOWED_DIRS` | Information disclosure | untracked |
| `AUTOXGB_ALLOWED_DIRS` is empty by default | Information disclosure | untracked |
| Studio and MCP models are saved as pickle | Elevation of privilege | untracked |
| FastWorker tasks take unrestricted model and output paths | Elevation of privilege | untracked |
| The MCP HTTP 4 MiB body cap and the Studio model-card escaping have no tests | Denial of service, Spoofing | untracked |

Update this page when a change moves a trust boundary, adds a route or tool,
or closes one of these gaps.
