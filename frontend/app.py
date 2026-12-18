"""
MedTranslate — Streamlit frontend.
Run: streamlit run frontend/app.py --server.port 8501
"""

import streamlit as st
import requests
import os
import hashlib

from analysis_client import analyze
from config import APP_TITLE, APP_SUBTITLE, BACKEND_URL
from components.upload_card import render_upload
from components.result_display import render_explanation
from components.structured_view import render_structured
from components.reference_materials import render_reference_materials
from components.disclaimer import render_disclaimer

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="MedTranslate",
    page_icon="🩺",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────
css_path = os.path.join(os.path.dirname(__file__), "styles", "custom.css")
if os.path.exists(css_path):
    with open(css_path, encoding="utf-8") as f:
        st.html(f"<style>{f.read()}</style>")

# ── Header ────────────────────────────────────────────────────────────
st.title(APP_TITLE)
st.caption(APP_SUBTITLE)
st.info(
    "Для демонстрации используйте вымышленный пример. Перед загрузкой закройте "
    "ФИО, дату рождения, штрихкоды и другие личные данные."
)
st.divider()


def clear_document():
    st.session_state.pop("analysis_upload_identity", None)
    st.session_state.pop("analysis_result", None)
    # A new uploader key also clears the file selected in the browser.
    st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1


# ── Upload section ────────────────────────────────────────────────────
uploaded_file = render_upload()

if uploaded_file is not None:
    upload_identity = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
    if st.session_state.get("analysis_upload_identity") != upload_identity:
        st.session_state["analysis_upload_identity"] = upload_identity
        st.session_state["analysis_result"] = None

    modes = {"reference": "Быстрая справка", "explanation": "Объяснение модели"}
    mode = st.radio(
        "Что показать после анализа",
        options=list(modes),
        format_func=modes.__getitem__,
        index=0 if os.getenv("FAST_ANALYSIS_DEFAULT", "").lower() == "true" else 1,
        horizontal=True,
    )
    if st.button("🔍 Анализировать", type="primary", width="stretch"):
        # A failed request must not leave the previous analysis visible.
        st.session_state["analysis_result"] = None
        message = (
            "Читаем документ и ищем термины в справочнике."
            if mode == "reference"
            else "Читаем документ и готовим объяснение. Это может занять несколько минут."
        )
        with st.spinner(message):
            try:
                st.session_state["analysis_result"] = analyze(uploaded_file, BACKEND_URL, mode=mode)
            except requests.exceptions.Timeout:
                st.error("⏱ Сервер не ответил вовремя. Попробуйте ещё раз.")
            except requests.exceptions.ConnectionError:
                st.error("❌ Не удалось подключиться к серверу.")
            except requests.exceptions.HTTPError as e:
                # Never expose raw backend errors, OCR text or stack traces.
                messages = {
                    400: "Проверьте формат изображения. Поддерживаются PNG и JPEG.",
                    408: "Загрузка прервалась. Попробуйте ещё раз.",
                    413: "Файл слишком большой. Уменьшите размер изображения.",
                    422: "Не удалось прочитать документ. Попробуйте более чёткий снимок.",
                    429: "Сервис занят. Повторите попытку через минуту.",
                    502: "Модель не смогла обработать документ. Попробуйте ещё раз.",
                    503: "Сервис временно недоступен. Повторите попытку позже.",
                    504: "Модель не успела ответить. Попробуйте загрузить меньший фрагмент документа.",
                }
                status = e.response.status_code if e.response is not None else None
                st.error(messages.get(status, "Не удалось обработать документ. Попробуйте позже."))
            except (ValueError, requests.exceptions.RequestException):
                st.error("❌ Сервер вернул некорректный ответ. Попробуйте ещё раз.")
    st.button("Очистить файл и результат", on_click=clear_document)
else:
    st.session_state.pop("analysis_upload_identity", None)
    st.session_state.pop("analysis_result", None)

# ── Results ─────────────────────────────────────────────────────────
data = st.session_state.get("analysis_result")
if data is not None:
    st.divider()
    if data.get("mode") == "reference":
        st.subheader("Справка из глоссария")
        st.text(data["explanation"])
    else:
        render_explanation(data["explanation"])

    with st.expander("📋 Структурированные данные"):
        render_structured(data["structured"])

    render_reference_materials(data.get("retrieved_materials"))

    render_disclaimer()
