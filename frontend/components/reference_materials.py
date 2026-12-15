"""Display external reference materials returned by the analysis API."""

from urllib.parse import urlsplit

import streamlit as st

SOURCE_LABELS = {
    "wikipedia_ru": "Википедия на русском языке",
    "wikidata": "Викиданные",
    "llm_generated": "Описание сгенерировано моделью",
}


def _safe_http_url(value):
    """Only enable links to the two sources used by the glossary builders."""
    if not isinstance(value, str) or any(c.isspace() or c == "\\" for c in value):
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    sources = {"ru.wikipedia.org": "/wiki/", "www.wikidata.org": "/entity/"}
    prefix = sources.get(parsed.netloc)
    if parsed.scheme not in {"http", "https"} or not prefix or not parsed.path.startswith(prefix):
        return None
    return f"https://{parsed.netloc}{parsed.path}"


def render_reference_materials(materials):
    """Render a collapsed list of retrieved materials, if any were returned."""
    if not isinstance(materials, list) or not materials:
        return

    with st.expander("📚 Найденные справочные материалы", expanded=False):
        st.caption(
            "Результаты поиска для справки. Они не являются цитатами, "
            "подтверждающими каждое утверждение модели."
        )
        for material in materials:
            if not isinstance(material, dict) or not isinstance(material.get("term"), str):
                continue
            st.text(material["term"])
            source = material.get("source")
            st.text(SOURCE_LABELS.get(source, source or "Источник не указан"))
            url = _safe_http_url(material.get("source_url"))
            if url:
                st.link_button("Открыть источник", url)
            else:
                st.text("Ссылка не указана")
