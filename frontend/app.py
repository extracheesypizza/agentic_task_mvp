"""
MedTranslate — Streamlit frontend.
Run: streamlit run frontend/app.py --server.port 8501
"""

import hashlib
import os
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import requests
import streamlit as st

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
    "Для демо нажмите **«Загрузить демо-бланк»**, затем **«Анализировать»**. "
    "Вымышленный бланк уже встроен, свои данные загружать не нужно."
)
st.divider()


def clear_document():
    st.session_state.pop("analysis_upload_identity", None)
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("demo_selected", None)
    # A new uploader key also clears the file selected in the browser.
    st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1


class DemoUpload(BytesIO):
    type = "image/png"


def select_demo_document():
    clear_document()
    st.session_state["demo_selected"] = True


def render_demo_upload():
    try:
        sample = Path(__file__).with_name("assets").joinpath("demo.png").read_bytes()
    except OSError:
        st.session_state.pop("demo_selected", None)
        st.error("Демо-бланк недоступен. Можно загрузить изображение вручную.")
        return None

    encoded = b64encode(sample).decode("ascii")
    st.subheader("Демо-бланк")
    st.html(
        f'<img src="data:image/png;base64,{encoded}" width="100%" '
        'style="max-width: 640px" alt="Вымышленный бланк с показателями HGB и TSH">'
    )
    return DemoUpload(sample)


def run_analysis(upload, mode, *, demo=False):
    # A failed request must not leave the previous analysis visible.
    st.session_state["analysis_result"] = None
    message = (
        "Читаем документ и ищем термины в справочнике."
        if mode == "reference"
        else "Читаем документ и готовим объяснение. Это может занять несколько минут."
    )
    with st.spinner(message):
        try:
            result = analyze(upload, BACKEND_URL, mode=mode)
            if demo:
                result["source"] = "demo"
            st.session_state["analysis_result"] = result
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


# ── Upload section ────────────────────────────────────────────────────
demo_upload = render_demo_upload() if st.session_state.get("demo_selected") else None
uploaded_file = demo_upload if demo_upload is not None else render_upload()
upload_identity = None
if uploaded_file is not None:
    source = "demo" if demo_upload is not None else "upload"
    upload_identity = (source, hashlib.sha256(uploaded_file.getvalue()).hexdigest())

if st.session_state.get("analysis_upload_identity") != upload_identity:
    st.session_state["analysis_upload_identity"] = upload_identity
    st.session_state["analysis_result"] = None

if uploaded_file is not None:
    modes = {"reference": "Быстрая справка", "explanation": "Объяснение модели"}
    mode = st.radio(
        "Что показать после анализа",
        options=list(modes),
        format_func=modes.__getitem__,
        index=0 if os.getenv("FAST_ANALYSIS_DEFAULT", "").lower() == "true" else 1,
        horizontal=True,
    )
    if st.button("🔍 Анализировать", type="primary", width="stretch"):
        run_analysis(uploaded_file, mode, demo=demo_upload is not None)
    st.button("Очистить файл и результат", on_click=clear_document)

if demo_upload is None:
    st.button(
        "Загрузить демо-бланк",
        type="primary" if uploaded_file is None else "secondary",
        width="stretch",
        help="Подставить вымышленный PNG с HGB и TSH.",
        on_click=select_demo_document,
    )

# ── Results ─────────────────────────────────────────────────────────
data = st.session_state.get("analysis_result")
if data is not None:
    st.divider()
    if data.get("source") == "demo":
        st.caption("Результат для вымышленного демо-бланка с HGB и TSH.")
    if data.get("mode") == "reference":
        st.subheader("Справка из глоссария")
        st.text(data["explanation"])
    else:
        render_explanation(data["explanation"])

    with st.expander("📋 Структурированные данные", expanded=True):
        render_structured(data["structured"])

    render_reference_materials(data.get("retrieved_materials"))

    render_disclaimer()
