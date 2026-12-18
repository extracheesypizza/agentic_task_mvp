"""Real FastAPI request/response tests; OCR, retrieval and LLM are test doubles."""

import asyncio
import importlib.util
import io
import sys
import types
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import APIConnectionError, APITimeoutError
from PIL import Image, UnidentifiedImageError

from backend.services.safety import DISCLAIMER


@pytest.fixture
def api(monkeypatch):
    # Avoid importing Chroma/Torch or running the production model-loading lifespan.
    retriever = types.ModuleType("backend.rag.retriever")
    retriever.get_context_with_materials = Mock(return_value=("Synthetic reference", []))
    with monkeypatch.context() as local:
        local.setitem(sys.modules, "backend.rag.retriever", retriever)
        spec = importlib.util.spec_from_file_location("analyze_under_test", Path(__file__).parents[1] / "backend/routers/upload.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    for name, value in {
        "extract_text_from_image": "Гемоглобин 123 г/л. Синтетический бланк.",
        "extract_structured": {"document_type": "lab_result", "findings": [{"parameter": "Гемоглобин", "value": "123"}], "medications": []},
        "get_context_with_materials": ("Synthetic reference", []),
        "explain": "Синтетическое объяснение.",
    }.items():
        monkeypatch.setattr(module, name, Mock(return_value=value))
    app = FastAPI()
    app.include_router(module.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, module


def upload(client, content=b"synthetic", mime="image/png"):
    return client.post("/api/analyze", files={"file": ("sample.png", content, mime)})


def test_response_omits_raw_ocr_and_is_not_cacheable(api):
    client, module = api
    response = upload(client)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert set(response.json()) == {"structured", "explanation", "retrieved_materials"}
    assert module.extract_text_from_image.return_value not in response.text
    assert response.json()["retrieved_materials"] == []
    assert response.json()["structured"]["findings"][0]["value"] == "123"
    module.get_context_with_materials.assert_called_once_with(["Гемоглобин"])
    assert DISCLAIMER in response.json()["explanation"]


def test_rejects_non_image_before_processing(api):
    client, module = api
    assert upload(client, mime="application/pdf").status_code == 400
    module.extract_text_from_image.assert_not_called()


def test_rejects_large_upload_before_processing(api, monkeypatch):
    client, module = api
    monkeypatch.setattr(module.settings, "max_upload_size_mb", 1)
    assert upload(client, b"x" * (1024 * 1024 + 1)).status_code == 413
    module.extract_text_from_image.assert_not_called()


def test_rejects_declared_oversize_before_multipart_parsing(api, monkeypatch):
    client, module = api
    parse = Mock(side_effect=AssertionError("unexpected multipart parsing"))
    monkeypatch.setattr(module.Request, "form", parse)
    response = client.post("/api/analyze", headers={"Content-Length": "999999999"})
    assert response.status_code == 413
    parse.assert_not_called()


def test_limits_streamed_form_even_without_content_length(api, monkeypatch):
    client, module = api
    monkeypatch.setattr(module.settings, "max_upload_size_mb", 1)
    # This request omits Content-Length and never terminates its file part.
    chunks = iter([
        b'--test\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n',
        b"x" * (1024 * 1024),
        b"x" * module.FORM_OVERHEAD,
    ])
    response = client.post(
        "/api/analyze", content=chunks, headers={"Content-Type": "multipart/form-data; boundary=test"}
    )
    assert response.status_code == 413
    module.extract_text_from_image.assert_not_called()


def test_rejects_multiple_files(api):
    client, module = api
    part = ("file", ("file.png", b"sample", "image/png"))
    assert client.post("/api/analyze", files=[part, part]).status_code == 400
    module.extract_text_from_image.assert_not_called()


def test_busy_service_rejects_more_work_and_recovers(api, monkeypatch):
    client, module = api
    monkeypatch.setattr(module, "_slots", threading.BoundedSemaphore(1))
    with module._slots:
        assert upload(client).status_code == 429
        module.extract_text_from_image.assert_not_called()
    assert upload(client).status_code == 200


def test_slow_form_releases_capacity_after_timeout(api, monkeypatch):
    client, module = api
    monkeypatch.setattr(module, "_slots", threading.BoundedSemaphore(1))

    async def stalled(*args, **kwargs):
        await asyncio.sleep(10)

    with monkeypatch.context() as local:
        local.setattr(module, "FORM_TIMEOUT_SECONDS", 0.01)
        local.setattr(module.Request, "form", stalled)
        assert upload(client).status_code == 408
    assert upload(client).status_code == 200


def test_too_much_text_stops_before_model(api):
    client, module = api
    module.extract_text_from_image.return_value = "x" * (module.MAX_OCR_CHARS + 1)
    assert upload(client).status_code == 422
    module.extract_structured.assert_not_called()


@pytest.mark.parametrize("stage,status", [("extract_text_from_image", 503), ("explain", 500)])
def test_internal_errors_never_echo_document(api, caplog, stage, status):
    client, module = api
    getattr(module, stage).side_effect = TypeError("PRIVATE_DOCUMENT_TEXT")
    response = upload(client)
    assert response.status_code == status
    assert "PRIVATE_DOCUMENT_TEXT" not in response.text + caplog.text


@pytest.mark.parametrize("failure", [ValueError("invalid shape"), ValueError("invalid JSON")])
def test_bad_extraction_returns_502(api, failure):
    client, module = api
    module.extract_structured.side_effect = failure
    assert upload(client).status_code == 502
    module.explain.assert_not_called()


def test_unreadable_extraction_stops_pipeline(api):
    client, module = api
    module.extract_structured.return_value = {"document_type": "unreadable", "findings": [], "medications": []}
    assert upload(client).status_code == 422
    module.get_context_with_materials.assert_not_called()
    module.explain.assert_not_called()


def test_short_ocr_stops_before_model(api):
    client, module = api
    module.extract_text_from_image.return_value = ""
    assert upload(client).status_code == 422
    module.extract_structured.assert_not_called()


def test_invalid_image_returns_422(api):
    client, module = api
    module.extract_text_from_image.side_effect = UnidentifiedImageError("invalid image")
    assert upload(client).status_code == 422


@pytest.mark.parametrize("stage", ["extract_structured", "explain"])
def test_provider_outage_returns_503(api, stage):
    client, module = api
    getattr(module, stage).side_effect = APIConnectionError(request=httpx.Request("POST", "http://model.invalid"))
    assert upload(client).status_code == 503


def test_retrieval_outage_returns_503_without_generating(api):
    client, module = api
    module.get_context_with_materials.side_effect = RuntimeError("index unavailable")
    assert upload(client).status_code == 503
    module.explain.assert_not_called()


def test_prescription_without_findings_skips_retrieval(api):
    client, module = api
    module.extract_structured.return_value = {"document_type": "prescription", "findings": [], "medications": [{"name": "as printed"}]}
    response = upload(client)
    assert response.status_code == 200
    assert response.json()["retrieved_materials"] == []
    module.get_context_with_materials.assert_not_called()
    module.explain.assert_called_once_with(module.extract_structured.return_value, "")


def test_empty_explanation_returns_502(api):
    client, module = api
    module.explain.return_value = "   "
    assert upload(client).status_code == 502


def test_materials_are_returned_separately_without_changing_explanation_context(api):
    client, module = api
    materials = [
        {"term": "Hb", "source": "wikipedia_ru", "source_url": "https://example.org/Hb"},
        {"term": "Protein", "source": None, "source_url": None},
    ]
    module.get_context_with_materials.return_value = ("Unchanged context", materials)
    response = upload(client)
    assert response.status_code == 200
    assert response.json()["retrieved_materials"] == materials
    module.explain.assert_called_once_with(module.extract_structured.return_value, "Unchanged context")
    module.get_context_with_materials.assert_called_once_with(["Гемоглобин"])


@pytest.mark.parametrize("content", [None, "", "   "])
def test_real_explainer_rejects_empty_model_response_without_rag(api, monkeypatch, content):
    from backend.services import explainer
    client, module = api
    module.extract_structured.return_value = {"document_type": "prescription", "findings": [], "medications": [{"name": "as printed"}]}
    monkeypatch.setattr(module, "explain", explainer.explain)
    monkeypatch.setattr(explainer, "chat", Mock(return_value=content))
    assert upload(client).status_code == 502


def test_real_ocr_decode_rejects_corrupt_image(api, monkeypatch):
    from backend.services.ocr import extract_text_from_image
    client, module = api
    monkeypatch.setattr(module, "extract_text_from_image", extract_text_from_image)
    assert upload(client, b"not an image").status_code == 422


@pytest.mark.parametrize("fmt,mime", [("GIF", "image/png"), ("PNG", "image/jpeg"), ("JPEG", "image/png")])
def test_real_decoder_rejects_spoofed_content(api, monkeypatch, fmt, mime):
    from backend.services import ocr
    client, module = api
    image = io.BytesIO()
    Image.new("RGB", (10, 10)).save(image, format=fmt)
    engine = Mock()
    monkeypatch.setattr(ocr.pytesseract, "image_to_string", engine)
    monkeypatch.setattr(module, "extract_text_from_image", ocr.extract_text_from_image)
    assert upload(client, image.getvalue(), mime).status_code == 422
    engine.assert_not_called()


@pytest.mark.parametrize("limit", ["MAX_PIXELS", "MAX_SIDE"])
def test_real_decoder_checks_header_before_allocating_pixels(api, monkeypatch, limit):
    from backend.services import ocr
    client, module = api
    image = io.BytesIO()
    Image.new("RGB", (10, 10)).save(image, format="PNG")
    monkeypatch.setattr(ocr, limit, 9)
    monkeypatch.setattr(module, "extract_text_from_image", ocr.extract_text_from_image)
    convert = Mock()
    monkeypatch.setattr(Image.Image, "convert", convert)
    assert upload(client, image.getvalue()).status_code == 422
    convert.assert_not_called()


def test_real_decoder_rejects_animated_png(api, monkeypatch):
    from backend.services import ocr
    client, module = api
    image = io.BytesIO()
    first = Image.new("RGB", (10, 10), "white")
    second = Image.new("RGB", (10, 10), "black")
    first.save(image, format="PNG", save_all=True, append_images=[second])
    monkeypatch.setattr(module, "extract_text_from_image", ocr.extract_text_from_image)
    assert upload(client, image.getvalue()).status_code == 422
    module.extract_structured.assert_not_called()


def test_real_jpeg_decode_supplies_ocr_timeout(api, monkeypatch):
    from backend.services import ocr
    client, module = api
    image = io.BytesIO()
    Image.new("RGB", (10, 10)).save(image, format="JPEG")
    engine = Mock(return_value=module.extract_text_from_image.return_value)
    monkeypatch.setattr(ocr.pytesseract, "image_to_string", engine)
    monkeypatch.setattr(module, "extract_text_from_image", ocr.extract_text_from_image)
    assert upload(client, image.getvalue(), "image/jpeg").status_code == 200
    assert engine.call_args.kwargs["timeout"] == ocr.OCR_TIMEOUT_SECONDS > 0


def test_pipeline_with_real_image_decode_parser_and_explainer(api, monkeypatch):
    """Exercise actual stage boundaries, substituting only OCR engine, RAG and LLM."""
    import json
    import pytesseract
    from backend.services import extractor, explainer, ocr

    client, module = api
    monkeypatch.setattr(module, "extract_text_from_image", ocr.extract_text_from_image)
    monkeypatch.setattr(module, "extract_structured", extractor.extract_structured)
    monkeypatch.setattr(module, "explain", explainer.explain)
    monkeypatch.setattr(pytesseract, "image_to_string", Mock(return_value="Гемоглобин 123,0 г/л. Синтетический документ."))
    monkeypatch.setattr(extractor, "chat", Mock(return_value=json.dumps({
        "document_type": "lab_result", "findings": [{"parameter": "Гемоглобин", "value": "123,0", "unit": "г/л"}],
    })))
    explanation_chat = Mock(return_value="Гемоглобин: 123,0 г/л. Обсудите результат с врачом.")
    monkeypatch.setattr(explainer, "chat", explanation_chat)
    image = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(image, format="PNG")
    response = upload(client, image.getvalue())
    assert response.status_code == 200
    assert response.json()["structured"]["findings"][0]["value"] == "123,0"
    prompt = explanation_chat.call_args.kwargs["user_prompt"]
    assert "Synthetic reference" in prompt
    assert "123,0" in prompt
    assert DISCLAIMER in response.json()["explanation"]


def test_slow_analysis_does_not_block_other_api_requests(api):
    client, module = api
    started, release = threading.Event(), threading.Event()

    def slow_ocr(*args, **kwargs):
        started.set()
        assert release.wait(5), "test did not release OCR worker"
        return "Гемоглобин 123 г/л. Синтетический документ."

    module.extract_text_from_image.side_effect = slow_ocr

    @client.app.get("/probe")
    async def probe():
        return {"ok": True}

    with ThreadPoolExecutor(max_workers=2) as pool:
        analysis = pool.submit(upload, client)
        try:
            assert started.wait(3)
            response = pool.submit(client.get, "/probe").result(timeout=2)
            assert response.status_code == 200
            assert not analysis.done()
        finally:
            release.set()
        assert analysis.result(timeout=3).status_code == 200


@pytest.mark.parametrize("stage", ["extract_structured", "explain"])
def test_model_timeout_returns_504(api, stage):
    client, module = api
    getattr(module, stage).side_effect = APITimeoutError(request=httpx.Request("POST", "http://model.invalid"))
    assert upload(client).status_code == 504


def test_reference_mode_returns_glossary_without_a_second_model_call(api):
    client, module = api
    module.get_context_with_materials.return_value = ("Гемоглобин — переносит кислород.", [{"term": "Гемоглобин"}])
    response = client.post("/api/analyze", params={"mode": "reference"}, files={"file": ("sample.png", b"fixture", "image/png")})
    assert response.status_code == 200
    assert response.json()["structured"]["findings"][0]["value"] == "123"
    assert "переносит кислород" in response.json()["explanation"]
    assert response.json()["retrieved_materials"] == [{"term": "Гемоглобин"}]
    module.get_context_with_materials.assert_called_once_with(["Гемоглобин"], reference_only=True)
    module.explain.assert_not_called()
