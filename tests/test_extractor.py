"""Model-output regressions, using the real parser and no model server."""

import json
from unittest.mock import Mock

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError

from backend.services import extractor


VALID = {
    "document_type": "lab_result",
    "findings": [{"parameter": "Гемоглобин", "value": "123,0", "unit": "г/л"}],
    "medications": [],
}


def reply(monkeypatch, payload):
    chat = Mock(return_value=payload)
    monkeypatch.setattr(extractor, "chat", chat)
    return chat


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "Result: {}\nDone."])
def test_valid_extraction_preserves_document_values(monkeypatch, wrapper):
    reply(monkeypatch, wrapper.format(json.dumps(VALID)))
    result = extractor.extract_structured("synthetic OCR")
    assert result["findings"][0]["value"] == "123,0"
    assert result["findings"][0]["unit"] == "г/л"


@pytest.mark.parametrize("payload", [
    [], None, 42,
    {"document_type": "invented", "findings": [{"parameter": "Hb"}]},
    {"document_type": "lab_result", "findings": "wrong"},
    {"document_type": "lab_result", "findings": ["wrong"]},
    {"document_type": "lab_result", "findings": [{"parameter": ["Hb"]}]},
    {"document_type": "lab_result", "findings": [{"parameter": "Hb", "status": "diagnosed"}]},
    {"document_type": "prescription", "medications": "wrong"},
    {"document_type": "lab_result", "findings": [], "medications": []},
    {**VALID, "findings": [{"parameter": "  "}]},
    {**VALID, "findings": [{"parameter": "Hb", "value": float("inf")}]},
    {**VALID, "medications": [{}]},
])
def test_invalid_shapes_retry_then_raise_value_error(monkeypatch, payload):
    chat = reply(monkeypatch, json.dumps(payload))
    with pytest.raises(ValueError):
        extractor.extract_structured("synthetic OCR", max_retries=2)
    assert chat.call_count == 2


def test_unreadable_is_a_valid_terminal_result(monkeypatch):
    payload = {"document_type": "unreadable", "findings": [], "medications": []}
    chat = reply(monkeypatch, json.dumps(payload))
    assert extractor.extract_structured("garbled OCR")["document_type"] == "unreadable"
    chat.assert_called_once()


def test_prescription_normalizes_null_findings(monkeypatch):
    reply(monkeypatch, json.dumps({"document_type": "prescription", "findings": None,
                                  "medications": [{"name": "as printed", "dosage": None}]}))
    result = extractor.extract_structured("synthetic OCR")
    assert result["findings"] == []
    assert result["medications"][0]["dosage"] is None


def test_bad_response_can_recover_on_next_attempt(monkeypatch):
    chat = Mock(side_effect=["not json", json.dumps(VALID)])
    monkeypatch.setattr(extractor, "chat", chat)
    assert extractor.extract_structured("synthetic OCR")["document_type"] == "lab_result"
    assert chat.call_count == 2


def test_provider_failure_is_distinct_from_bad_data(monkeypatch):
    chat = Mock(side_effect=APIConnectionError(request=httpx.Request("POST", "http://model.invalid")))
    monkeypatch.setattr(extractor, "chat", chat)
    with pytest.raises(RuntimeError):
        extractor.extract_structured("synthetic OCR", max_retries=2)
    assert chat.call_count == 2


@pytest.mark.parametrize("payload", [None, "", "   ", "[]", "null"])
def test_empty_or_non_object_model_content_is_validation_error(monkeypatch, payload):
    reply(monkeypatch, payload)
    with pytest.raises(ValueError):
        extractor.extract_structured("synthetic OCR", max_retries=1)


@pytest.mark.parametrize("value", [123, 123.5, "123,0", None])
def test_numeric_and_missing_values_are_not_rewritten(monkeypatch, value):
    payload = {**VALID, "findings": [{"parameter": "Hb", "value": value}]}
    reply(monkeypatch, json.dumps(payload))
    result = extractor.extract_structured("synthetic OCR")
    assert result["findings"][0]["value"] == value
    assert type(result["findings"][0]["value"]) is type(value)


def test_personal_metadata_is_discarded(monkeypatch):
    payload = {**VALID, "patient_info": {"date": "2026-10-16"}, "raw_notes": "as printed"}
    reply(monkeypatch, json.dumps(payload))
    result = extractor.extract_structured("synthetic OCR")
    assert "patient_info" not in result
    assert "raw_notes" not in result


@pytest.mark.parametrize("status", ["critical", "unreadable"])
def test_statuses_already_supported_by_original_frontend_are_preserved(monkeypatch, status):
    payload = {**VALID, "findings": [{"parameter": "Hb", "value": "123", "status": status}]}
    chat = reply(monkeypatch, json.dumps(payload))
    assert extractor.extract_structured(f"Hb 123 {status}")["findings"][0]["status"] == status
    chat.assert_called_once()


@pytest.mark.parametrize(("line", "status", "expected"), [
    ("Hb 123 г/л", "normal", "unknown"),
    ("Hb 123 г/л", "critical", "unknown"),
    ("Hb 123 г/л критично", "critical", "critical"),
    ("Hb 123 г/л не в норме", "normal", "unknown"),
    ("Hb 123 г/л\nДругой 44 г/л выше нормы", "above_normal", "unknown"),
    ("Hb 123,4 г/л ниже нормы", "below_normal", "unknown"),
    ("Hb 123 г/л выше нормы", "below_normal", "unknown"),
    ("Hb 123 г/л выше нормы", "unknown", "unknown"),
    ("Hb 123 г/л выше нормы", "above_normal", "above_normal"),
    ("Hb | 123 | г/л | ↓", "below_normal", "below_normal"),
    ("Hb: 123 г/л в норме", "normal", "normal"),
])
def test_status_requires_agreeing_mark_on_same_row(monkeypatch, line, status, expected):
    row = {"parameter": "Hb", "value": "123", "unit": "г/л", "status": status}
    reply(monkeypatch, json.dumps({**VALID, "findings": [row]}))
    result = extractor.extract_structured(line)
    assert result["findings"][0]["status"] == expected


def test_string_null_is_missing_and_not_a_medication(monkeypatch):
    payload = {
        **VALID,
        "findings": [{"parameter": "Hb", "value": "123,0", "unit": "null", "reference_range": " NULL "}],
        "medications": [{"name": "null"}],
    }
    reply(monkeypatch, json.dumps(payload))
    result = extractor.extract_structured("Hb 123,0")
    assert result["findings"][0]["unit"] is None
    assert result["findings"][0]["reference_range"] is None
    assert result["findings"][0]["value"] == "123,0"
    assert result["medications"] == []


def test_placeholder_alone_is_not_a_valid_prescription(monkeypatch):
    reply(monkeypatch, json.dumps({"document_type": "prescription", "medications": [{"name": "null"}]}))
    with pytest.raises(ValueError):
        extractor.extract_structured("Пустой бланк", max_retries=1)


def test_model_timeout_is_not_retried(monkeypatch):
    chat = Mock(side_effect=APITimeoutError(request=httpx.Request("POST", "http://model.invalid")))
    monkeypatch.setattr(extractor, "chat", chat)
    with pytest.raises(APITimeoutError):
        extractor.extract_structured("synthetic OCR", max_retries=2)
    chat.assert_called_once()


@pytest.mark.parametrize(
    ("value", "interval", "source", "expected"),
    [
        ("138", "120-160", "HGB 138g/L 120-160", "normal"),
        ("120", "120-160", "HGB 120 g/L 120-160", "normal"),
        ("160", "120-160", "HGB 160 g/L 120-160", "normal"),
        ("119", "120-160", "HGB 119 g/L 120-160", "below_normal"),
        ("161", "120-160", "HGB 161 g/L 120-160", "above_normal"),
        ("2.10", "0.40 – 4.00", "HGB | 2,10 | g/L | 0,40-4,00", "normal"),
        ("-1.10", "-4.00–-0.50", "HGB −1,10 g/L −4,00 - −0,50", "normal"),
        ("138", None, "HGB 138 g/L", "unknown"),
        ("138", "120-160", "HGB 138 g/L\nИнтервал 120-160", "unknown"),
        ("138", "120-160", "HGB 136 g/L 120-160", "unknown"),
        ("138", "120-160", "HGB <138 g/L 120-160", "unknown"),
        ("138", "120-160", "HGB 138 mg/L 120-160", "unknown"),
        ("138", "120-160", "HGB 138 g/L 130-150", "unknown"),
        ("138", "160-120", "HGB 138 g/L 160-120", "unknown"),
        ("138", "<160", "HGB 138 g/L <160", "unknown"),
        ("138", "120-160", "HGB 138 g/L 120-160 или 130-150", "unknown"),
        ("138", "120-160", "HGB 138 g/L\nИной 150 g/L 120-160", "unknown"),
        ("138", "120-160", "HGB 138 g/L 120-160 Критично", "unknown"),
    ],
)
def test_status_is_compared_only_with_a_confirmed_closed_interval(monkeypatch, value, interval, source, expected):
    finding = {"parameter": "HGB", "value": value, "unit": "g/L", "reference_range": interval, "status": "unknown"}
    reply(monkeypatch, json.dumps({**VALID, "findings": [finding]}))
    result = extractor.extract_structured(source)
    assert result["findings"][0]["status"] == expected
    assert result["findings"][0]["value"] == value
    assert result["findings"][0]["reference_range"] == interval


def test_confirmed_critical_flag_is_not_overridden_by_range(monkeypatch):
    finding = {"parameter": "HGB", "value": "138", "unit": "g/L", "reference_range": "120-160", "status": "critical"}
    reply(monkeypatch, json.dumps({**VALID, "findings": [finding]}))
    result = extractor.extract_structured("HGB 138 g/L 120-160 критично")
    assert result["findings"][0]["status"] == "critical"
