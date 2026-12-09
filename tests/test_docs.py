"""Keeps the documentation honest: no dead links, every doc indexed."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
MD_FILES = [ROOT / "README.md", ROOT / "AGENTS.md", ROOT / "WORK_SPLIT.md", *sorted(DOCS.glob("*.md"))]

LINK = re.compile(r"\]\(([^)\s]+)")
SKIP = ("http://", "https://", "#", "mailto:")


def test_relative_links_resolve():
    broken = []
    for path in MD_FILES:
        for target in LINK.findall(path.read_text(encoding="utf-8")):
            if target.startswith(SKIP):
                continue
            relative = target.split("#")[0]
            if relative and not (path.parent / relative).exists():
                broken.append(f"{path.relative_to(ROOT)} -> {target}")
    assert not broken, "broken links:\n" + "\n".join(broken)


def test_every_doc_is_indexed():
    index = (DOCS / "README.md").read_text(encoding="utf-8")
    unlisted = [
        path.name
        for path in sorted(DOCS.glob("*.md"))
        if path.name != "README.md" and path.name not in index
    ]
    assert not unlisted, f"add these to docs/README.md: {unlisted}"


def test_readme_points_to_the_key_documents():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for target in ("docs/README.md", "docs/FLOW.md", "AGENTS.md", "WORK_SPLIT.md"):
        assert target in readme, f"README should link to {target}"


def test_agents_rules_still_match_reality():
    """The rules file names files that must exist, and no top-level doc sprawl."""
    agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for target in ("src/data.py", "scripts/fetch_pklot.py", "docs/FLOW.md"):
        assert target in agents
        assert (ROOT / target).exists(), f"AGENTS.md mentions missing {target}"

    top_level = sorted(path.name for path in ROOT.glob("*.md"))
    assert top_level == ["AGENTS.md", "README.md", "WORK_SPLIT.md"], (
        "new top-level docs belong in docs/: " + str(top_level)
    )
