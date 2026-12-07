"""Render the bundled user guide's Markdown the same way the online docs do."""

from typing import Any

import markdown

# The online docs render the same pages with Python-Markdown, using the extensions in
# zensical.toml plus "toc" and "tables", which Zensical always adds. Keeping the two
# identical makes the in-app guide match the site, heading anchors included.
# tests/resources/test_user_guide.py fails if they drift apart.
MARKDOWN_EXTENSIONS: dict[str, dict[str, Any]] = {
    "toc": {},
    "tables": {},
    "admonition": {},
    "md_in_html": {},
    "pymdownx.highlight": {
        "anchor_linenums": True,
        "line_spans": "__span",
        "pygments_lang_class": True,
    },
    "pymdownx.inlinehilite": {},
    "pymdownx.snippets": {},
    "pymdownx.superfences": {},
    "pymdownx.tabbed": {"alternate_style": True},
}


def render_markdown(text: str) -> str:
    """Render user guide markdown to HTML the same way the online docs do.

    Args:
        text: Markdown source of a user guide page.

    Returns:
        The rendered HTML fragment.
    """
    return markdown.markdown(
        text, extensions=list(MARKDOWN_EXTENSIONS), extension_configs=MARKDOWN_EXTENSIONS
    )
