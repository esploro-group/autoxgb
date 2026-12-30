# Changelog fragments

For each pull request touching `src/`, add one Markdown fragment named
`<issue-or-PR-number>.<type>.md`. If there is no issue number, use
`+slug.<type>.md` with a unique descriptive slug (for example,
`+model-validation.fixed.md`). Describe the user-visible change in Markdown.
Multi-line entries are allowed. Omit a leading bullet and the issue reference;
Towncrier adds them where applicable.

Use the following types, in release section order:

- `added` for new features.
- `changed` for changes to existing behaviour.
- `fixed` for bug fixes.
- `removed` for removed features.
- `security` for security fixes.
- `migrations` for upgrade or data migration notes.

Example: `377.changed.md` could contain
`Changelog fragments prevent conflicts between unrelated pull requests.`

Prefer fragments to directly editing `CHANGELOG.md`. Existing PRs that edit
the changelog still pass during the transition. The `skip-changelog` label
continues to work.

See [the release instructions](../CONTRIBUTING.md#releases).
