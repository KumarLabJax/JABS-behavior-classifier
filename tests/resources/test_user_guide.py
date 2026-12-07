"""Tests for rendering the bundled user guide's Markdown."""

import re
from pathlib import Path
from typing import Any

import pytest

from jabs.resources import DOCS_DIR
from jabs.resources.user_guide import MARKDOWN_EXTENSIONS, render_markdown

ZENSICAL_TOML = Path(__file__).parents[2] / "zensical.toml"
USER_GUIDE_DIR = Path(str(DOCS_DIR / "user_guide"))
LIST_MARKER = re.compile(r"^( *)(?:[-*+]|\d+\.) ")
CODE_FENCE = re.compile(r"^\s*(?:```|~~~)")


def _site_markdown_extensions() -> dict[str, dict[str, Any]]:
    """Return the extensions the online docs render with, resolved the way Zensical does."""
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    config = tomllib.loads(ZENSICAL_TOML.read_text(encoding="utf-8"))
    declared = dict(config["project"]["markdown_extensions"])
    # Zensical lets pymdownx extension names omit their quotes, so TOML nests them.
    for name, conf in declared.pop("pymdownx", {}).items():
        declared[f"pymdownx.{name}"] = conf
    # Zensical always adds toc and tables; a declared config overrides the default.
    return {"toc": {}, "tables": {}, **declared}


def test_markdown_extensions_match_online_docs() -> None:
    """The in-app guide renders with the same extensions and settings as the site."""
    assert _site_markdown_extensions() == MARKDOWN_EXTENSIONS


def test_render_markdown_admonition() -> None:
    """Admonitions render as styled blocks, not as literal ``!!!`` text."""
    html = render_markdown('!!! warning "Careful"\n    Body text.\n')

    assert '<div class="admonition warning">' in html
    assert '<p class="admonition-title">Careful</p>' in html
    assert "!!!" not in html


def test_render_markdown_keeps_intraword_underscores() -> None:
    """Underscores inside identifiers are not treated as emphasis."""
    html = render_markdown("predicted_class_postprocessed is optional")

    assert "predicted_class_postprocessed" in html
    assert "<em>" not in html


def test_render_markdown_repeated_heading_ids_match_site() -> None:
    """Repeated headings get the same ``_1`` suffixed ids the site gives them."""
    html = render_markdown("## Output Files\n\ntext\n\n## Output Files\n")

    assert 'id="output-files"' in html
    assert 'id="output-files_1"' in html


def test_user_guide_nested_lists_use_four_space_indents() -> None:
    """Every list marker in the guide is indented by a multiple of 4 spaces.

    Python-Markdown nests a list only when it is indented 4 spaces; a 2 or 3 space
    indent silently flattens the sub-list into its parent, in the app and online.
    """
    misindented = []
    for page in sorted(USER_GUIDE_DIR.glob("*.md")):
        in_fence = False
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            if CODE_FENCE.match(line):
                in_fence = not in_fence
            elif not in_fence and (m := LIST_MARKER.match(line)) and len(m.group(1)) % 4:
                misindented.append(f"{page.name}:{number}")

    assert not misindented, f"list items not indented by a multiple of 4: {misindented}"
