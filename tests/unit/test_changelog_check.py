"""Exercise the changelog gate using real commits, without GitHub Actions."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_changelog.py"


class TestChangelogCheck(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        self.write("CHANGELOG.md", "# Changelog\n\n## [Unreleased]\n\n- Old entry.\n")
        self.write("src/model.py", "value = 1\n")
        self.write("changelog.d/1.fixed.md", "Existing fragment.\n")
        self.base = self.commit("Base")

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def write(self, path, content):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def check(self, head, *, base=None, labels=()):
        event = self.root.parent / (self.root.name + "-event.json")
        self.addCleanup(event.unlink, missing_ok=True)
        event.write_text(
            json.dumps(
                {
                    "pull_request": {
                        "base": {"sha": base or self.base},
                        "head": {"sha": head},
                        "labels": [{"name": label} for label in labels],
                    }
                }
            ),
            encoding="utf-8",
        )
        return subprocess.run(
            [sys.executable, str(SCRIPT)],
            cwd=self.root,
            env={**os.environ, "GITHUB_EVENT_PATH": str(event)},
            capture_output=True,
            text=True,
            check=False,
        )

    def test_source_change_with_fragment_passes(self):
        self.write("src/model.py", "value = 2\n")
        self.write("changelog.d/377.fixed.md", "Correct the model.\n")
        result = self.check(self.commit("Fix"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("adds a changelog fragment", result.stdout)

    def test_source_change_without_changelog_fails(self):
        self.write("src/model.py", "value = 2\n")
        result = self.check(self.commit("Fix"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Add a changelog.d/", result.stderr)

    def test_legacy_entry_passes(self):
        self.write("src/model.py", "value = 2\n")
        self.write("CHANGELOG.md", "# Changelog\n\n## [Unreleased]\n\n- Old entry.\n- Fix.\n")
        self.assertEqual(self.check(self.commit("Legacy fix")).returncode, 0)

    def test_orphan_multiline_fragment_passes(self):
        self.write("src/model.py", "value = 2\n")
        self.write("changelog.d/+model-fix.fixed.md", "First line.\nSecond line.\n")
        self.assertEqual(self.check(self.commit("Orphan fix")).returncode, 0)

    def test_numbered_multiline_fragment_passes(self):
        self.write("src/model.py", "value = 2\n")
        self.write("changelog.d/2.migrations.md", "First line.\nSecond line.\n")
        self.assertEqual(self.check(self.commit("Migration")).returncode, 0)

    def test_legacy_changelog_edit_outside_unreleased_passes(self):
        self.write("src/model.py", "value = 2\n")
        self.write("CHANGELOG.md", "# Project changelog\n\n## [Unreleased]\n\n- Old entry.\n")
        self.assertEqual(self.check(self.commit("Legacy edit")).returncode, 0)

    def test_documents_only_pass(self):
        self.write("README.md", "Documentation.\n")
        self.assertEqual(self.check(self.commit("Docs")).returncode, 0)

    def test_skip_label_passes(self):
        self.write("src/model.py", "value = 2\n")
        self.assertEqual(self.check(self.commit("Fix"), labels=["skip-changelog"]).returncode, 0)

    def test_invalid_or_modified_fragments_fail(self):
        for path, content in (
            ("changelog.d/README.md", "Documentation.\n"),
            ("changelog.d/2.unknown.md", "Wrong type.\n"),
            ("changelog.d/2.fixed.md", "  \n"),
            ("changelog.d/1.fixed.md", "Edited existing fragment.\n"),
        ):
            with self.subTest(path=path):
                self.git("reset", "--hard", self.base)
                self.write("src/model.py", "value = 2\n")
                self.write(path, content)
                self.assertNotEqual(self.check(self.commit("Invalid fragment")).returncode, 0)

    def test_independent_fragments_merge(self):
        self.git("checkout", "-qb", "first", self.base)
        self.write("src/first.py", "value = 1\n")
        self.write("changelog.d/2.added.md", "First feature.\n")
        first = self.commit("First")
        self.git("checkout", "-qb", "second", self.base)
        self.write("src/second.py", "value = 2\n")
        self.write("changelog.d/3.fixed.md", "Second fix.\n")
        second = self.commit("Second")
        self.assertEqual(self.check(first).returncode, 0)
        self.assertEqual(self.check(second, base=first).returncode, 0)
        self.git("merge", "--no-edit", "first")
        self.assertTrue((self.root / "changelog.d/2.added.md").exists())
        self.assertTrue((self.root / "changelog.d/3.fixed.md").exists())
