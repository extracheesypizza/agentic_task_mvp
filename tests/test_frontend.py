import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
sys.path.insert(0, str(FRONTEND))


class FakeResponse:
    status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return {
            "explanation": "Анализ готов",
            "structured": {"document_type": "lab_result", "findings": []},
        }


class MaterialsResponse(FakeResponse):
    def json(self):
        return {
            "explanation": "Анализ готов",
            "structured": {"document_type": "lab_result", "findings": []},
            "retrieved_materials": [
                {
                    "term": "<script>alert(1)</script>",
                    "source": "wikipedia_ru",
                    "source_url": "https://ru.wikipedia.org/wiki/Hb",
                }
            ],
        }


def test_analysis_result_survives_raw_json_toggle(monkeypatch):
    import requests
    import components.upload_card as upload_card

    uploaded = SimpleNamespace(
        name="result.png",
        type="image/png",
        size=4,
        getvalue=lambda: b"image",
    )
    monkeypatch.setattr(upload_card, "render_upload", lambda: uploaded)
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: FakeResponse())

    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    assert not app.exception
    app.button[0].click().run()

    assert "Анализ готов" in [element.value for element in app.text]
    app.expander[0].toggle[0].set_value(True).run()

    assert "Анализ готов" in [element.value for element in app.text]


def test_new_upload_clears_previous_analysis(monkeypatch):
    import requests
    import components.upload_card as upload_card

    def make_upload(content):
        return SimpleNamespace(
            name="result.png",
            type="image/png",
            size=len(content),
            getvalue=lambda: content,
        )

    current_upload = [make_upload(b"first image")]
    monkeypatch.setattr(upload_card, "render_upload", lambda: current_upload[0])
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: FakeResponse())

    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert "Анализ готов" in [element.value for element in app.text]

    current_upload[0] = make_upload(b"different image")
    app.run()

    assert "Анализ готов" not in [element.value for element in app.text]


def test_invalid_analysis_response_shows_friendly_error(monkeypatch):
    import requests
    import components.upload_card as upload_card

    uploaded = SimpleNamespace(
        name="result.png",
        type="image/png",
        size=4,
        getvalue=lambda: b"image",
    )

    class InvalidResponse(FakeResponse):
        def raise_for_status(self):
            return None

        def json(self):
            return ["unexpected", "shape"]

    current_response = [FakeResponse()]
    monkeypatch.setattr(upload_card, "render_upload", lambda: uploaded)
    monkeypatch.setattr(
        requests.Session, "post", lambda *args, **kwargs: current_response[0]
    )

    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert "Анализ готов" in [element.value for element in app.text]

    current_response[0] = InvalidResponse()
    app.button[0].click().run()

    assert not app.exception
    assert "Анализ готов" not in [element.value for element in app.text]
    assert any(
        "Сервер вернул некорректный ответ" in element.value for element in app.error
    )


def test_retrieved_materials_are_shown_as_literal_text_with_safe_link(monkeypatch):
    import requests
    import components.upload_card as upload_card

    uploaded = SimpleNamespace(
        name="result.png", type="image/png", size=4, getvalue=lambda: b"image"
    )
    monkeypatch.setattr(upload_card, "render_upload", lambda: uploaded)
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: MaterialsResponse())

    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert not app.exception

    assert [item.label for item in app.expander] == [
        "📋 Структурированные данные",
        "📚 Найденные справочные материалы",
    ]
    assert "<script>alert(1)</script>" in [element.value for element in app.text]
    assert "Википедия на русском языке" in [element.value for element in app.text]
    assert any("не являются цитатами" in item.value for item in app.caption)
    links = app.get("link_button")
    assert len(links) == 1
    assert links[0].proto.url == "https://ru.wikipedia.org/wiki/Hb"


@pytest.mark.parametrize(
    "source_url, include_url",
    [
        (None, True),
        (None, False),
        ("javascript:alert(1)", True),
        ("https://[broken", True),
        ("https://example.org:bad", True),
        ("https://example.org/wiki/Hb", True),
        ("https://ru.wikipedia.org@evil.example/wiki/Hb", True),
        ("https://ru.wikipedia.org.evil.example/wiki/Hb", True),
    ],
)
def test_material_without_safe_url_has_source_and_no_link(monkeypatch, source_url, include_url):
    import requests
    import components.upload_card as upload_card

    class NoUrlResponse(FakeResponse):
        def json(self):
            material = {"term": "Гемоглобин", "source": None}
            if include_url:
                material["source_url"] = source_url
            return {
                "explanation": "Готово",
                "structured": {},
                "retrieved_materials": [material],
            }

    uploaded = SimpleNamespace(
        name="result.png", type="image/png", size=4, getvalue=lambda: b"image"
    )
    monkeypatch.setattr(upload_card, "render_upload", lambda: uploaded)
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: NoUrlResponse())
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert not app.exception

    assert "Источник не указан" in [element.value for element in app.text]
    assert "Ссылка не указана" in [element.value for element in app.text]
    assert not app.get("link_button")


def test_material_expander_hidden_when_missing_or_empty_and_survives_rerun(monkeypatch):
    import requests
    import components.upload_card as upload_card

    uploaded = SimpleNamespace(
        name="result.png", type="image/png", size=4, getvalue=lambda: b"image"
    )
    responses = [MaterialsResponse()]
    monkeypatch.setattr(upload_card, "render_upload", lambda: uploaded)
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: responses[0])

    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.expander) == 2
    assert "<script>alert(1)</script>" in [element.value for element in app.text]
    app.run()
    assert not app.exception
    assert "<script>alert(1)</script>" in [element.value for element in app.text]

    class EmptyResponse(FakeResponse):
        def json(self):
            return {"explanation": "Готово", "structured": {}, "retrieved_materials": []}

    responses[0] = EmptyResponse()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.expander) == 1

    class MissingResponse(FakeResponse):
        def json(self):
            return {"explanation": "Готово", "structured": {}}

    responses[0] = MissingResponse()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.expander) == 1


def test_model_text_is_literal_and_clear_starts_a_new_upload(monkeypatch):
    import requests
    import components.upload_card as upload_card

    marker = "![tracking](https://external.example/scan)"

    class ModelResponse(FakeResponse):
        def json(self):
            return {
                "explanation": marker,
                "structured": {
                    "findings": [{"parameter": marker, "value": 0, "reference_range": marker}],
                    "medications": [{"name": marker}],
                },
            }

    uploaded = SimpleNamespace(type="image/png", getvalue=lambda: b"image")
    monkeypatch.setattr(upload_card, "render_upload", lambda: uploaded)
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: ModelResponse())
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert not app.exception
    assert sum(marker in item.value for item in app.text) == 4
    assert not any(marker in item.value for item in [*app.markdown, *app.caption])

    app.button[1].click().run()
    assert not app.exception
    assert app.session_state["upload_version"] == 1
    assert app.session_state["analysis_result"] is None
    assert not any(marker in item.value for item in app.text)


def test_backend_error_does_not_echo_private_data(monkeypatch):
    import requests
    import components.upload_card as upload_card

    uploaded = SimpleNamespace(type="image/png", getvalue=lambda: b"image")
    response = requests.Response()
    response.status_code = 422
    response._content = b"private data"
    monkeypatch.setattr(upload_card, "render_upload", lambda: uploaded)
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: response)
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert not app.exception
    assert "Не удалось прочитать" in app.error[0].value
    assert "private data" not in app.error[0].value


def test_preview_rejects_mislabeled_images_before_display(monkeypatch):
    from io import BytesIO
    from unittest.mock import Mock
    from PIL import Image
    from components import upload_card

    buf = BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    upload = SimpleNamespace(type="image/jpeg", size=len(buf.getvalue()), getvalue=buf.getvalue)
    monkeypatch.setattr(upload_card.st, "file_uploader", lambda **kw: upload)
    show = Mock()
    monkeypatch.setattr(upload_card.st, "html", show)
    assert upload_card.render_upload() is None
    show.assert_not_called()
    upload.type = "image/png"
    assert upload_card.render_upload() is upload
    show.assert_called_once()
    assert '<img src="data:image/jpeg;base64,' in show.call_args.args[0]
    assert "/media/" not in show.call_args.args[0]


def test_demo_fast_mode_sends_reference_and_labels_the_result(monkeypatch):
    from unittest.mock import Mock
    import requests
    import components.upload_card as upload_card

    monkeypatch.setenv("FAST_ANALYSIS_DEFAULT", "true")
    monkeypatch.setattr(upload_card, "render_upload", lambda: SimpleNamespace(
        type="image/png", getvalue=lambda: b"image",
    ))
    post = Mock(return_value=FakeResponse())
    monkeypatch.setattr(requests.Session, "post", post)
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()
    assert not app.exception
    assert post.call_args.kwargs["params"] == {"mode": "reference"}
    assert "Справка из глоссария" in [element.value for element in app.subheader]
    app.radio[0].set_value("explanation").run()
    app.button[0].click().run()
    assert post.call_args.kwargs["params"] is None


def test_demo_load_shows_png_and_waits_for_selected_analysis_mode(monkeypatch):
    from base64 import b64encode
    from unittest.mock import Mock

    import requests
    import streamlit as st
    import components.upload_card as upload_card

    previews = []
    expected = (FRONTEND / "assets" / "demo.png").read_bytes()
    expected_image = b64encode(expected).decode("ascii")

    def render_html(body):
        if "data:image/png" in body:
            assert f"data:image/png;base64,{expected_image}" in body
            previews.append(body)

    post = Mock(return_value=FakeResponse())
    monkeypatch.setenv("FAST_ANALYSIS_DEFAULT", "true")
    monkeypatch.setattr(st, "html", render_html)
    monkeypatch.setattr(upload_card, "render_upload", lambda: None)
    monkeypatch.setattr(requests.Session, "post", post)
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    assert not previews
    next(button for button in app.button if button.label == "Загрузить демо-бланк").click().run()

    assert not app.exception
    assert len(previews) == 1
    assert app.radio[0].value == "reference"
    post.assert_not_called()
    app.button[0].click().run()

    post.assert_called_once()
    assert post.call_args.kwargs["files"]["file"] == ("document.png", expected, "image/png")
    assert post.call_args.kwargs["params"] == {"mode": "reference"}
    assert "Справка из глоссария" in [element.value for element in app.subheader]
    assert app.session_state["analysis_result"]["source"] == "demo"

    app.radio[0].set_value("explanation").run()
    assert post.call_count == 1
    app.button[0].click().run()
    assert post.call_count == 2
    assert post.call_args.kwargs["params"] is None
    assert post.call_args.kwargs["files"]["file"] == ("document.png", expected, "image/png")
    assert "Объяснение простыми словами" in [element.value.removeprefix("📝 ") for element in app.subheader]

    next(button for button in app.button if button.label == "Очистить файл и результат").click().run()
    assert "Демо-бланк" not in [element.value for element in app.subheader]
    assert not app.radio
    assert post.call_count == 2


def test_result_shows_printed_bounds_and_plain_language_statuses(monkeypatch):
    import requests
    import components.upload_card as upload_card

    class IntervalsResponse(FakeResponse):
        def json(self):
            data = super().json()
            data["structured"]["findings"] = [
                {"parameter": "A", "value": "5", "reference_range": "4-6", "status": "normal"},
                {"parameter": "B", "value": "7", "reference_range": "4-6", "status": "above_normal"},
                {"parameter": "C", "value": "3", "reference_range": "4-6", "status": "below_normal"},
            ]
            return data

    monkeypatch.setattr(upload_card, "render_upload", lambda: SimpleNamespace(
        type="image/png", getvalue=lambda: b"image",
    ))
    monkeypatch.setattr(requests.Session, "post", lambda *args, **kwargs: IntervalsResponse())
    app = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=10).run()
    app.button[0].click().run()

    assert not app.exception
    values = [entry.value for entry in app.text]
    for label in ("В норме", "Выше нормы", "Ниже нормы", "Референсные значения: 4-6"):
        assert any(label in value for value in values)
