# Studio guide

Studio is a local web UI over the same engine as the CLI. It is useful when you
want to look at folds, SHAP and model cards without writing code.

![Training with live Optuna progress](assets/screenshots/studio-training.png)

## Start

```bash
uv run autoxgb serve --port 8000                  # API, data stored in ./data
cd studio-ui/dashboard && npm ci && npm run dev   # UI on http://localhost:3000
```

## Workflow

1. **Datasets.** Upload a CSV. Studio stores it under `--data-dir` and shows
   row and column counts and a preview.
2. **Training.** Pick the dataset, target and task type. Leave
   *Time column* empty for a random stratified holdout. Choose a date column to
   get expanding-window walk-forward tuning and an out-of-time holdout of the
   most recent *Test Split* rows (see
   [time-series-validation.md](time-series-validation.md)). The status panel
   shows Optuna's trial count and best score so far, polled from the API.
3. **Experiments.** Open an experiment to see:
   - holdout metrics, labelled *out-of-time holdout* or *holdout*;
   - the validation description and, for walk-forward runs, a per-fold table
     with test windows and mean ± sd;
   - SHAP importance (mean |SHAP| on held-out rows);
   - **Generate model card**: renders the card and offers it as a `.md` download.

![Walk-forward fold table](assets/screenshots/studio-walk-forward.png)

4. **Models.** Every completed experiment saves a model. Activate one, download
   it, or open its experiment to score it again.

![Saved models](assets/screenshots/studio-models.png)

## Training and cancellation

Studio runs one training job at a time in a local subprocess. The server queues
additional runs. You can leave the page and return via **Experiments → View training**.
Use **Cancel training** to stop a queued job or request cancellation of a running
one. The current trial can take time to finish. Wait for `cancelled` before deleting
the experiment or dataset. Cancellation does not remove completed models.

Studio records job state in `autoxgb.db`. After a server restart, completed runs
retain their results. Jobs that lost their worker show `interrupted`, or
`cancelled` if cancellation was pending. Start a new run to retry an interrupted
experiment. A restart does not resume trials.

## API

The UI talks to these endpoints, which you can also script against:

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/datasets` | Upload a `.csv`, `.parquet` or `.pq` file (multipart `file`) |
| `GET` | `/api/datasets` | List datasets |
| `POST` | `/api/experiments` | Start training (`dataset_id`, `name`, `target_column`, `task`, `n_trials`, `test_size`, optional `timestamp_column`) |
| `GET` | `/api/experiments/{id}` | Status, progress message, metrics, config (validation, walk-forward), feature importance |
| `GET` | `/api/train/{id}/status` | Training status, progress, message and metrics |
| `POST` | `/api/train/{id}/cancel` | Request cancellation and return the current status |
| `GET` | `/api/experiments/{id}/model-card` | Model card as Markdown |
| `GET` | `/api/models` | Saved models (`id`, `experimentName`, `task`, `metrics`, `isActive`, `fileSize`, `createdAt`) |
| `PATCH` | `/api/models/{id}/active` | Body `{"isActive": true}` marks one model active |
| `GET` | `/api/models/{id}/download` | The model as a `.pkl` file (a pickle: load only models you trust) |
| `POST` | `/api/models/{id}/predict` | Body `{"data": [{...raw feature values...}]}`; returns `predictions`, and `classes` and `probabilities` for classifiers |

Interactive docs are at `http://127.0.0.1:8000/docs` while the server runs.

## Limits

- Single user and no authentication by default, SQLite. It is meant for a workstation.
  To share it, turn on bearer tokens with scopes (`read`, `train`, `admin`):
  `autoxgb hash-token --name alice --scope train >> tokens.toml`, then
  `autoxgb serve --host 0.0.0.0 --tokens-file tokens.toml`. Every route except
  `/health` then needs `Authorization: Bearer <token>`; deleting, activating and
  downloading models need `admin`. In the browser, store the token with
  `localStorage.setItem('autoxgb.apiToken', '<token>')`. All users share one data
  directory. See [SECURITY.md](../SECURITY.md#optional-token-authentication), which also
  covers single sign-on through a reverse proxy.
- Binding to a non-loopback host without tokens logs a warning; `--insecure-no-auth`
  silences it.
- Browser requests are accepted only from the Studio's origins (`http://localhost:3000`,
  `http://127.0.0.1:3000`) and from the API's own origin; other sites get `403`. If you
  serve the UI from somewhere else, allow it explicitly with
  `autoxgb serve --cors-origin http://localhost:5173` (repeatable) or
  `AUTOXGB_CORS_ORIGINS=origin1,origin2`. Wildcards are refused.
- On loopback (the default `--host 127.0.0.1`) the API also rejects requests whose `Host`
  header is not `localhost`, `127.0.0.1` or `::1`, to block DNS rebinding. Set
  `AUTOXGB_ALLOWED_HOSTS` (comma-separated, or `*` to disable) if you need other names.
- The Chat and Pipelines views were removed before the open-source release
  (they called endpoints that were never implemented). For conversational use,
  connect an assistant to the [MCP server](mcp.md).
