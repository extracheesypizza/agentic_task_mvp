"""File upload widget with preview and validation."""

import io
from base64 import b64encode

import streamlit as st
from PIL import Image

from config import ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_MB


def render_upload():
    """Renders the upload area. Returns the uploaded file or None."""

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded = st.file_uploader(
            label=f"Загрузите фото анализа (PNG, JPG, до {MAX_UPLOAD_SIZE_MB} МБ)",
            type=ALLOWED_EXTENSIONS,
            key=f"document_{st.session_state.get('upload_version', 0)}",
            help="Сфотографируйте результат анализа так, чтобы текст был читаемым.",
        )

    with col2:
        if uploaded is not None:
            # Validate size
            size_mb = uploaded.size / (1024 * 1024)
            if size_mb > MAX_UPLOAD_SIZE_MB:
                st.warning(f"⚠️ Файл слишком большой ({size_mb:.1f} МБ). Максимум: {MAX_UPLOAD_SIZE_MB} МБ.")
                return None

            # Check dimensions before decoding any pixels for the preview.
            try:
                with Image.open(io.BytesIO(uploaded.getvalue()), formats=("PNG", "JPEG")) as image:
                    if max(image.size) > 8192 or image.width * image.height > 16_000_000:
                        st.warning("Уменьшите снимок до 16 Мп и 8192 пикселей по каждой стороне.")
                        return None
                    mime = "image/jpeg" if uploaded.type == "image/jpg" else uploaded.type
                    if image.get_format_mimetype() != mime or getattr(image, "n_frames", 1) != 1:
                        st.warning("Выберите одно неподвижное изображение PNG или JPEG.")
                        return None
                    image.thumbnail((600, 600))
                    with io.BytesIO() as thumbnail:
                        preview = image.convert("RGB")
                        preview.info.clear()
                        preview.save(thumbnail, format="JPEG", quality=80)
                        encoded = b64encode(thumbnail.getvalue()).decode("ascii")
                    # Deliver the preview in the current Streamlit session.
                    st.html(f'<img src="data:image/jpeg;base64,{encoded}" alt="Предпросмотр" width="100%">')
                    st.caption("Предпросмотр")
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                st.warning("Не удалось прочитать файл. Выберите изображение PNG или JPEG.")
                return None

    return uploaded
