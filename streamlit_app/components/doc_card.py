from __future__ import annotations

import streamlit as st


def section_title(title: str) -> None:
    st.markdown(f"### {title}")
