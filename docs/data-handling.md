# Data handling

This page describes what AutoXGBoost reads, writes and sends. The location and
lifetime of any copy depend on the entry point and the integrations you enable.

| Component | Reads | Writes and retention | Network |
| --- | --- | --- | --- |
| CLI training | The input table supplied to the command. | Model and integrity files in the selected output location. Manage those files separately from the input. | The training command shown here reads the supplied local file; public dataset download helpers are separate. See [CLI training](../src/autoxgb/cli/main.py#L44) and [model serialization](../src/autoxgb/training/trainer.py#L988). |
| Python trainer | The caller's feature and target data. | A fit keeps fitted state in memory. Explicit `save(path)` writes the model and preprocessor together with training metadata and an integrity digest. | Saving to a local path does not send that file to a remote service. See [trainer save](../src/autoxgb/training/trainer.py#L988). |
| Studio API | Uploaded CSV or Parquet files and the associated SQLite records. | A copy goes under `--data-dir/datasets`; SQLite records file and column information. Training writes a model under `--data-dir/models` and records the run in SQLite. See the separate deletion operations below. | The upload is a request to the Studio server you selected. The built-in chat handler creates a local assistant. See [upload](../src/autoxgb/api/server.py#L255), [training](../src/autoxgb/api/server.py#L587) and [chat](../src/autoxgb/api/server.py#L1024). |
| MCP server | Client-supplied dataset paths for profile and training operations, and prediction rows supplied to a tool. Restrict allowed dataset directories with `AUTOXGB_ALLOWED_DIRS`. | The workspace under `AUTOXGB_HOME` (default `~/.autoxgb`) stores model, metadata and any generated model card. These files and the source dataset are separate. | The default transport is stdio. If you select HTTP, tool inputs and results travel between the client and server over that connection. See [tools](../src/autoxgb/mcp_server.py#L163) and [workspace training](../src/autoxgb/workspace.py#L156). |
| Public dataset helpers | Public UCI or FRED data when requested. | The cache lives at `AUTOXGB_CACHE` or `~/.cache/autoxgb`. Delete the cache files separately if no longer needed. | Fetches from the public source if needed, including on an explicit refresh. See [cache and download functions](../src/autoxgb/datasets.py#L29). |
| S3 storage | The objects selected by the configured backend. | Writes and deletes objects under the configured bucket and key prefix. A Studio deletion does not delete these separately managed copies. | An explicit S3 operation sends the selected object contents to the configured S3 service when writing. See [S3 storage](../src/autoxgb/storage/s3.py#L55). |
| MLflow | A fitted trainer, and an input example and model card only when supplied to `log_to_mlflow`. | Logs parameters, metrics, validation metadata, the trainer package and any accompanying integrity files. If supplied, the model card and input example are included as well. Retention depends on the configured MLflow storage. | An explicit call writes to the configured tracking and artifact stores, which can be remote. See [MLflow integration](../src/autoxgb/integrations/mlflow.py#L52). |
| ONNX | The fitted XGBoost booster. | An explicit export writes the ONNX graph to the requested file. It does not package the Python preprocessing pipeline. | The exporter writes a local file. See [ONNX export](../src/autoxgb/integrations/onnx.py#L33). |

## Studio deletion and backups

- **Delete a dataset:** [`delete_dataset`](../src/autoxgb/api/server.py#L323) removes the uploaded copy and its dataset and suggestion records. It does not delete the original input file you uploaded, the experiment record or the trained model.
- **Delete an experiment:** [`delete_experiment`](../src/autoxgb/api/server.py#L853) removes the experiment record. It does not delete the trained model or its record.
- **Delete a model:** [`delete_model`](../src/autoxgb/api/server.py#L941) removes the associated model file, its integrity sidecars and the model record. The operations do not remove the SQLite database itself.
- **Backup and restore:** [`backup_studio`](../src/autoxgb/_studio_data.py#L125) bundles a SQLite snapshot and the `datasets`, `models` and `pipelines` directories. Run backups while no jobs are writing. [`restore_studio`](../src/autoxgb/_studio_data.py#L153) restores a trusted archive into a new data directory. Once created, an archive is a separate copy; later deletes do not change it. Neither do they change copies that were downloaded, exported or sent to other storage.

These are application-level removals, not a guarantee of secure erasure.

## Optional assistant providers

The [Python assistant](../src/autoxgb/assistant/conversational.py#L73) defaults to
local mode. If you explicitly select a provider, the [request builder](../src/autoxgb/assistant/conversational.py#L574)
sends the **current user message** as the message content. It does not append
the assistant's local dataset, workspace or conversation history to that
request. Any content you place in the current message is part of the request.
The model selection and provider configuration determine the destination.
Studio's built-in chat uses the default local assistant, and the
[narrative generator](../src/autoxgb/narrative/generator.py#L10) uses local templates.

## Artifacts to review before sharing

- A saved [trainer](../src/autoxgb/training/trainer.py#L988) includes feature
  names and fitted preprocessing. [Categorical encoders](../src/autoxgb/preprocessing/encoder.py#L128)
  can retain learned category values or mappings.
- Model cards can include feature names and importance. For example, Studio
  can calculate held-out mean absolute SHAP values when producing
  [training results](../src/autoxgb/api/server.py#L680) and show them in a
  [model card](../src/autoxgb/api/server.py#L775). Review the actual card before
  sharing it rather than assuming all cards contain the same information.
- Use an encrypted data volume for datasets, models and backups where
  appropriate. Scope MCP reads to dedicated directories. Avoid including
  direct identifiers in features, message text or examples sent to integrations.
