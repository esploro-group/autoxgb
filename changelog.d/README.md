# Changelog fragments

For each pull request touching `src/`, add one file named
`<issue-or-PR-number>.<type>.md`. Write a single line of Markdown describing
the user-visible change, without a leading bullet or issue reference. Towncrier
adds the bullet and issue reference when building the changelog.

Use one of the following types:

- `added` for new features.
- `changed` for changes to existing behaviour.
- `migrations` for upgrade or data migration notes.
- `removed` for removed features.
- `fixed` for bug fixes.
- `security` for security fixes.

Example: `377.changed.md` could contain
`Changelog fragments prevent conflicts between unrelated pull requests.`

Do not edit `CHANGELOG.md` directly. Existing PRs with Unreleased entries
still pass during the transition. The `skip-changelog` label continues to work.

Contributors do not need to install Towncrier. See
[the release instructions](../CONTRIBUTING.md#releases) for the maintainer
commands.
