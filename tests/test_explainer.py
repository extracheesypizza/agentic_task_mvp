import json
from unittest.mock import Mock

import pytest

from backend.services import explainer


@pytest.mark.parametrize("rag_context", ["", "Synthetic reference"])
@pytest.mark.parametrize("content", [None, "", "   ", 123])
def test_empty_or_wrong_type_model_response_is_rejected_before_fallback(monkeypatch, rag_context, content):
    monkeypatch.setattr(explainer, "chat", Mock(return_value=content))
    with pytest.raises(ValueError):
        explainer.explain({"findings": []}, rag_context)


def test_valid_explanation_without_context_keeps_warning(monkeypatch):
    monkeypatch.setattr(explainer, "chat", Mock(return_value="Синтетическое объяснение."))
    result = explainer.explain({"findings": []}, "")
    assert result.startswith(explainer.NO_CONTEXT_FALLBACK)
    assert result.endswith("Синтетическое объяснение.")


@pytest.mark.parametrize("brief", [False, True])
def test_explanation_length_preserves_data_and_safety_rules(monkeypatch, brief):
    chat = Mock(return_value="Синтетическое объяснение.")
    monkeypatch.setattr(explainer, "chat", chat)
    monkeypatch.setattr(explainer.settings, "brief_explanation", brief)
    fields = {"findings": [{"parameter": "TSH", "value": "2.10", "unit": "mIU/L"}]}
    assert explainer.explain(fields, "Synthetic reference") == "Синтетическое объяснение."
    args = chat.call_args.kwargs
    assert args["max_tokens"] == (192 if brief else 1200)
    assert args["system_prompt"].startswith(explainer.EXPLANATION_PROMPT)
    assert (explainer.BRIEF_EXPLANATION_INSTRUCTION in args["system_prompt"]) == brief
    assert json.loads(args["user_prompt"]) == {"документ": fields, "справочник": "Synthetic reference"}
