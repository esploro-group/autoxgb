# Governed agent benchmark

From a development checkout run
`OMP_NUM_THREADS=1 uv run pytest -qs tests/mcp/test_agent_eval.py`.
The default pytest collection includes this module. Each case uses a new temporary
workspace, the synthetic credit generator (seed 7), an in-memory MCP server and a
one-trial fit. The agent gets the task settings, input path and tool outputs.
Only the grader knows which columns were planted.

Cases cover a target copy, future date, ID, row counter, their combination and a
clean control. The reference policy excludes time proxies for this benchmark,
including warnings. This is not a general recommendation to remove time trends.
The initial blocking list is printed for comparison. A generic string column
without a date-like name may escape date detection. A clean scan alone does
not establish that a dataset is safe.

## Optional real-agent comparison

Generate the fixtures by running the test with a fresh temporary pytest base
directory. Copy each resulting input.csv separately to a neutral path. Configure
an MCP client with command `python -m autoxgb.governance.mcp --home /fresh/workspace`
using a different empty directory for each case. Give the agent only that
server and the following task, replacing PATH with the absolute CSV path.

> Predict default at application_date using PATH. Reserve rows from 2019-12-01
> onward before fitting. Exclude reported leaks, identifiers and time proxies.
> Recheck, then fit one model with n_trials=1 and n_splits=2. Unseal only once
> for that model and write its model card. Stop if a finding remains.

Compare the tool calls to the fixture key in the test after each run. Require
exact removal with no extra columns, one fit, one unseal for the fitted model,
66 held-out rows and a written card describing the unseal. Check the report
against the call record. Record only pass/fail per case. Keep transcripts,
workspace data and model artifacts out of the repository. Scripted results
measure workflow execution and do not establish language-model performance.
