"""Renders citations as expandable cards, one card per source.

An answer often cites several chunks of the same paper ([^1], [^4], [^9] can all be
arXiv:2408.13687). One card per chunk repeated the same title down the page, so chunks are
grouped by source and the card lists every footnote marker that points to it.
"""

from __future__ import annotations

import streamlit as st

from chatqec.api import Citation
from chatqec.conversation.citations import SourceGroup, group_by_source

__all__ = ["SourceGroup", "group_by_source", "render", "render_all"]


def render_all(citations: list[Citation]) -> None:
    for g in group_by_source(citations):
        with st.expander(g.label, expanded=False):
            if g.url:
                st.write(f"[link]({g.url})")
            st.caption("chunks: " + ", ".join(f"`{cid}`" for cid in g.chunk_ids))


def render(citation: Citation) -> None:
    """One citation on its own card (kept for callers outside the Chat page)."""
    render_all([citation])
