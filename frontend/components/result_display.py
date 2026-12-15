"""Renders the LLM-generated plain-language explanation."""

import streamlit as st


def render_explanation(text: str):
    """Treat model output as untrusted text, including Markdown image links."""
    st.subheader("📝 Объяснение простыми словами")
    st.text(text)
