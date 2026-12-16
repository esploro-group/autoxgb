"""Tests for links in the repository's llms.txt."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit


def test_llms_txt_relative_links_exist():
    """Check that every relative Markdown link points to an existing file."""
    repo_root = Path(__file__).resolve().parents[2]
    llms_file = repo_root / "llms.txt"
    content = llms_file.read_text(encoding="utf-8")

    links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", content)

    for link in links:
        parsed = urlsplit(link)

        # External URLs do not need local file checks.
        if parsed.scheme or parsed.netloc:
            continue

        path = unquote(parsed.path)
        if not path:
            continue

        target = (repo_root / path).resolve()

        assert target.is_relative_to(repo_root), (
            f"Link points outside the repository: {link}"
        )
        assert target.is_file(), f"Broken relative link in llms.txt: {link}"
