"""Check a pull request for a changelog fragment or a legacy Unreleased entry."""

import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True)


def entries(markdown):
    unreleased = re.search(
        r"^## \[Unreleased\][ \t]*\n(.*?)(?=^## |\Z)",
        markdown,
        re.MULTILINE | re.DOTALL,
    )
    if not unreleased:
        raise SystemExit("CHANGELOG.md is missing its [Unreleased] section.")
    body = re.sub(r"<!--.*?-->", "", unreleased[1], flags=re.DOTALL)
    items = re.findall(r"^[-*+] ([^\n]*(?:\n[ \t]+[^\n]*)*)", body, re.MULTILINE)
    return Counter(" ".join(item.split()) for item in items)


# Keep these fragment types in sync with [tool.towncrier] in pyproject.toml.
FRAGMENT = re.compile(
    r"changelog\.d/[1-9][0-9]*\.(added|changed|migrations|removed|fixed|security)\.md"
)


def has_new_fragment(merge_base, head):
    paths = git(
        "diff",
        "--name-only",
        "-z",
        "--diff-filter=A",
        "--find-renames",
        merge_base,
        head,
        "--",
        "changelog.d/",
    )
    for path in paths.split("\0"):
        if not FRAGMENT.fullmatch(path):
            continue
        # Only regular, non-empty, single-line Markdown files count.
        mode = git("ls-tree", head, "--", path).split(" ", 1)[0]
        if mode not in {"100644", "100755"}:
            continue
        lines = git("show", f"{head}:{path}").strip().splitlines()
        if len(lines) == 1 and lines[0].strip():
            return True
    return False


def main():
    pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
    if any(label["name"] == "skip-changelog" for label in pr["labels"]):
        print("Changelog check skipped by the skip-changelog label.")
        raise SystemExit(0)

    base, head = pr["base"]["sha"], pr["head"]["sha"]
    if not all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (base, head)):
        raise SystemExit("Missing or invalid pull request commit SHA.")
    merge_base = git("merge-base", base, head).strip()
    if not git("diff", "--name-only", "--no-renames", merge_base, head, "--", "src/"):
        print("No src/ changes; no changelog entry required.")
        raise SystemExit(0)

    if has_new_fragment(merge_base, head):
        print("The pull request adds a changelog fragment.")
        raise SystemExit(0)

    if not entries(git("show", f"{head}:CHANGELOG.md")) - entries(
        git("show", f"{merge_base}:CHANGELOG.md")
    ):
        raise SystemExit(
            "Add a one-line changelog.d/<issue>.{added,changed,migrations,removed,fixed,security}.md "
            "fragment or update an entry under [Unreleased] in CHANGELOG.md."
        )
    print("The pull request adds or updates an Unreleased changelog entry.")


if __name__ == "__main__":
    main()
