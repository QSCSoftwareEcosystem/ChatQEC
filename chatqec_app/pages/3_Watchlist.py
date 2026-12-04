"""Watchlist page — read-only view + 'Submit a source' link."""

from pathlib import Path

import streamlit as st

from chatqec_app.utils import render_branding

render_branding()
st.title("Watchlist")

wl_path = Path("sources/watchlist.yaml")
if not wl_path.exists():
    st.info("No watchlist yet.")
    st.stop()

st.code(wl_path.read_text(encoding="utf-8"), language="yaml")

st.markdown("---")
st.subheader("Submit a source")
st.write(
    "Open a GitHub issue with the source URL, its licence, and a one-line justification. "
    "Maintainers review it and ingest accepted sources; `chatqec watch refresh` also "
    "proposes new preprints and repository updates from the watchlist above for review."
)
st.link_button(
    "Submit a source",
    "https://github.com/QSCSoftwareEcosystem/ChatQEC/issues/new",
)
