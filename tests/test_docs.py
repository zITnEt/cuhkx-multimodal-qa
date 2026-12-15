"""Keep the public walkthrough executable and its local links valid."""

import re
from pathlib import Path

import pytest

from cuhkx.demo import main

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "usage.md"
SNIPPETS = re.findall(r"```python\n(.*?)\n```", GUIDE.read_text(encoding="utf-8"), re.DOTALL)


def test_readme_demo(capsys):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    main()
    assert f"```text\n{capsys.readouterr().out}```" in readme


@pytest.mark.parametrize("snippet", SNIPPETS, ids=["joint-actions", "emotion"])
def test_walkthrough(snippet):
    # Run each example in isolation, just as a reader would paste it.
    exec(compile(snippet, str(GUIDE), "exec"), {})


@pytest.mark.parametrize(
    "document",
    [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))],
    ids=lambda path: path.name,
)
def test_relative_links(document):
    for target in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf-8")):
        if target.startswith(("https://", "http://")):
            continue
        filename, _, anchor = target.partition("#")
        path = document.parent / filename if filename else document
        assert path.exists(), f"{document.name} links to missing path {target}"
        if anchor:
            headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.MULTILINE)
            slugs = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings}
            assert anchor in slugs, f"{document.name} links to missing heading {target}"
