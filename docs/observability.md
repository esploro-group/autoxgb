# Operating Studio and MCP

## Liveness and readiness

Use `GET /health` for liveness. It only checks that Studio can respond.
Use `GET /ready` before routing traffic. It returns 200 when Studio can
create and remove a temporary file in the data directory and open the
existing SQLite database, check its schema version and start a write
transaction. The check rolls back without changing any rows. It never
creates or migrates a database.

A 503 response includes a short `detail` indicating a data directory,
database or schema problem. A busy writer can also make the check fail
after a one-second SQLite lock timeout. Alert on sustained failures.
Check the mounted directory and database permissions, then consult
[upgrading Studio](upgrading.md) for a version mismatch.

## Correlating requests and training jobs

Set `AUTOXGB_LOG_FORMAT=json` for newline-delimited JSON on stderr.
The default is Rich. Each service record contains `time` (UTC), `level`,
`logger`, `message`, `request_id` and `job_id`. IDs outside their context,
such as on startup, are null. Studio echoes a proxy's `X-Request-ID`
of 1–128 ASCII letters, digits or `_.:-`, or generates a new ID.
Use opaque IDs that carry no user data. Match the response header to
the request log and the subsequent training transitions.

MCP assigns an ID to each tool call and carries it into background jobs.
Tool logs contain the tool name. HTTP logs use the route template or
`unmatched`. Neither records call arguments, bodies, data rows or query
strings. MCP stdio keeps stdout for protocol messages.

## Prometheus

Install the optional extra and explicitly enable the endpoint.
Without `AUTOXGB_METRICS=1`, `GET /metrics` is absent even if the
library is already installed.

```sh
pip install 'autoxgboost[observability]'
AUTOXGB_LOG_FORMAT=json AUTOXGB_METRICS=1 autoxgb serve --port 8000
```

From a second terminal on the same machine, run

```sh
curl -i -H 'X-Request-ID: example-42' http://127.0.0.1:8000/api/models
curl -i http://127.0.0.1:8000/ready
curl http://127.0.0.1:8000/metrics
```

Each Studio process has its own registry. Scrape each instance separately.
Counters reset when a process restarts. No model, job or request IDs appear
in labels.

| Signal | What it measures |
| --- | --- |
| `autoxgb_requests_total` | Requests by route template and HTTP status |
| `autoxgb_request_duration_seconds` | Time to response headers by route, excluding background training |
| `autoxgb_training_jobs_total` | Transitions to running, completed or failed by status |
| `autoxgb_trial_duration_seconds` | Individual Optuna trial durations |
| `autoxgb_predictions_total` | Prediction requests, including failed requests, regardless of batch size |
| `autoxgb_prediction_duration_seconds` | Time to response headers for prediction requests |

Track the 95th percentile of prediction duration alongside the error rate
on the prediction route. For the job failure fraction, divide failed
transitions by completed plus failed transitions over the same window.
Running transitions count starts, so they do not belong in that denominator.
