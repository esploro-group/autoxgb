"""Tests for links in the repository's llms.txt."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


def test_llms_txt_links_exist():
    """Check that local links in llms.txt point to existing files or directories."""
    repo_root = Path(__file__).resolve().parents[2]
    llms_file = repo_root / "llms.txt"
    content = llms_file.read_text(encoding="utf-8")

    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", content)
    checked_links = 0

    for link in links:
        parsed = urlsplit(link)
        path = unquote(parsed.path)

        if parsed.scheme or parsed.netloc:
            # GitHub links into this repository represent local paths.
            if parsed.scheme != "https" or parsed.netloc != "github.com":
                continue

            parts = path.lstrip("/").split("/", 4)
            if (
                len(parts) != 5
                or parts[:2] != ["esploro-group", "autoxgb"]
                or parts[2] not in {"blob", "tree"}
                or parts[3] != "main"
            ):
                continue

            target_path = parts[4]
            expected_type = parts[2]
        else:
            if not path:
                continue
            target_path = path
            expected_type = "blob"

        target = (repo_root / target_path).resolve()

        assert target.is_relative_to(repo_root), (
            f"Link points outside the repository: {link}"
        )

        if expected_type == "tree":
            assert target.is_dir(), (
                f"Broken directory link in llms.txt: {link}"
            )
        else:
            assert target.is_file(), f"Broken file link in llms.txt: {link}"

        checked_links += 1

    assert checked_links > 0, "No local links were checked in llms.txt"
