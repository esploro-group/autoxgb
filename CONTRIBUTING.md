# Contributing to AutoXGBoost

Thanks for helping. Bug reports, docs fixes, new finance templates, integrations
and validation improvements are all welcome.

## Finding and claiming work

- Open work is tracked on the roadmap board:
  https://github.com/orgs/esploro-group/projects/1
- Issues labelled `good first issue` are small and self-contained. Issues
  labelled `agent-ready` name the files involved and list "Done when" criteria.
  `domain-review` issues need finance or model-risk knowledge rather than code,
  and `research` issues are open questions where a notebook or write-up counts.
- To claim an issue, comment on it saying you are working on it. If nobody has
  claimed it, it is yours; if there has been no activity for two weeks, someone
  else may pick it up.
- Keep each pull request to one issue and link it with `Fixes #N`.
- [AGENTS.md](AGENTS.md) lists the layout, commands and conventions in one
  place, for people and coding agents alike.

## Set up

```bash
git clone https://github.com/esploro-group/autoxgb.git
cd autoxgb
uv sync --all-extras          # core, dev tools, MLflow/ONNX/LangChain/notebook extras
uv run pre-commit install     # optional
```

The Studio UI lives in `studio-ui/dashboard` (Vue 3 + Vite):

```bash
cd studio-ui/dashboard && npm ci && npm run dev
```

## Before you open a pull request

These are the checks CI runs:

```bash
OMP_NUM_THREADS=1 uv run pytest            # full suite, about 7 minutes on one core
uv run ruff check src tests examples scripts
uv run black --check src tests examples scripts
uv run mypy src
cd studio-ui/dashboard && npm run build    # if you touched the UI: vue-tsc type-check, then build
```

Audit the locked dependencies locally before a dependency or release pull request:

```bash
uv export --all-extras --format requirements-txt --no-hashes --no-emit-project -o /tmp/autoxgb-requirements.txt && uvx --python 3.12 pip-audit --disable-pip --no-deps --strict -r /tmp/autoxgb-requirements.txt
cd studio-ui/dashboard && npm ci && npm audit --omit=dev --audit-level=high
```

The same workflow uploads CycloneDX SBOMs for the Python package and the
Studio UI. Generate them locally with:

```bash
uv export --extra all --no-dev --format requirements-txt --no-hashes --no-emit-project -o /tmp/autoxgb-runtime-requirements.txt
uvx --python 3.12 --from cyclonedx-bom==9.0.2 cyclonedx-py requirements /tmp/autoxgb-runtime-requirements.txt --sv 1.6 --of JSON -o /tmp/autoxgboost-python.cdx.json
cd studio-ui/dashboard && npx --yes @cyclonedx/cyclonedx-npm@7.0.1 --omit dev --spec-version 1.6 --output-format JSON --output-file /tmp/autoxgboost-studio.cdx.json
```

Accepted advisories go in `.github/pip-audit-ignore.txt` with a reason and an
expiry date. Studio npm entries use the GHSA id with an `npm:` prefix.

`uv run black src tests examples scripts` and `uv run ruff check --fix ...` fix
most findings. The pre-commit hooks run the same tools.

- Put unit tests in `tests/unit/`, integration tests in `tests/integration/`,
  MCP tests in `tests/mcp/`, Studio API tests in `tests/api/`. Keep `n_trials`
  tiny (1-3) in tests.
- New features need a test. Bug fixes need a test that failed before the fix.
- Mark anything that takes more than ~10 s with `@pytest.mark.slow`.
- Tests that need network access must skip cleanly when offline.

## Ground rules for finance-facing code

- **No look-ahead.** Anything that touches time-ordered data must fit
  preprocessing, encoders and models on past rows only. If you add a validation
  scheme, add a test that asserts test windows start after train windows end.
- **No invented numbers.** Docs and examples may only quote metrics produced by
  code in this repo, with the dataset and settings that produced them.
- **No advice framing.** AutoXGBoost estimates models; it does not recommend
  trades, credit decisions or investments. Keep docs and tool descriptions that way.
- **No private data.** Use synthetic data or datasets whose licence allows
  redistribution (or download them at runtime).

## Releases

See the [versioning and compatibility policy](docs/versioning.md) before
changing public interfaces. Pull requests that change files under `src/`
must add a [changelog fragment](changelog.d/README.md), named
`changelog.d/<issue-or-PR-number>.<type>.md` or `changelog.d/+slug.<type>.md`
when there is no issue number, unless they carry the `skip-changelog` label.
Prefer fragments to direct edits to `CHANGELOG.md`. During the transition,
the check also accepts edits to `CHANGELOG.md`. Changing the label reruns just the changelog workflow.

Maintainers bump `__version__` in `src/autoxgb/__init__.py` and the version in
`mcp/server.json`. From the repository root, preview the fragments with
`uv run towncrier build --draft --version X.Y.Z`, then run
`uv run towncrier build --version X.Y.Z --yes` in the release PR to insert a
versioned section in `CHANGELOG.md` and remove the fragments. When any
legacy `[Unreleased]` entries remain, move them into the matching headings
of the generated release section, combining duplicate headings and retaining
migration notes. Keep the empty `[Unreleased]` heading and the Towncrier
marker above the release history. Review and commit the generated changelog
and fragment removals before pushing a `vX.Y.Z` tag. `.github/workflows/release.yml` checks that
the versions match, builds, runs `twine check` and publishes `autoxgboost` to
PyPI with trusted publishing.

## Commit style

Short imperative subject line (`Add walk-forward gap to CLI`), a body that
explains *why* when it is not obvious. One logical change per commit.

## Credit, and getting hired

- Every merged pull request puts you on this project's contributor wall and the [org wall](https://github.com/esploro-group), and you are credited by GitHub handle in the release notes.
- An [`integration` issue](https://github.com/search?q=org%3Aesploro-group+is%3Aissue+is%3Aopen+label%3Aintegration&type=issues) credits you on the walls of both projects it connects, and a no-code [`listing` issue](https://github.com/search?q=org%3Aesploro-group+is%3Aissue+is%3Aopen+label%3Alisting&type=issues) credits you once the list merges your entry. See [ways to contribute](https://github.com/esploro-group/.github/blob/main/notes/contributing-paths.md).
- Once you have a merged contribution, a complete GitHub profile and your own profile picture, add yourself to **[Esploro talent](https://github.com/esploro-group/talent)**, the hub where organisations find people for the new era of financial work. Your page links your merged pull requests as proof of work.

Contributions stay volunteer. Esploro doesn't broker work or take fees; organisations contact you directly.

## Licence

By contributing you agree that your contributions are licensed under the
[MIT License](LICENSE).
