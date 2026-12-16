"""Exercise the actual checked-in glossary without Chroma, models or network."""

import json

import pytest

from backend.rag import retriever
from backend.rag.lexical import Glossary, load_records
from scripts.evaluate_retrieval import CASES


@pytest.fixture(autouse=True)
def lexical_mode(monkeypatch):
    monkeypatch.setattr(retriever.settings, "rag_mode", "lexical")
    monkeypatch.setattr(retriever, "_get_collection", lambda: pytest.fail("unexpected Chroma call"))


def test_aliases_deduplicate_and_preserve_order_and_provenance():
    context, materials = retriever.get_context_with_materials(
        ["Hb", "Гемоглоби́н (Hgb)", "АЛТ", "HbA1c", "d‑димер"]
    )
    expected = ["Гемоглобин", "Аланинаминотрансфераза", "D-димер"]
    assert [m["term"] for m in materials] == expected
    assert materials[0]["source"] == "wikipedia_ru"
    assert context.count("**Гемоглобин**") == 1
    assert all(f"**{term}**" in context for term in expected)
    assert retriever.index_status()["ready"]


def test_ambiguous_names_and_unavailable_targets_fail_closed():
    record = {"term": "Гемоглобин", "plain": "definition"}
    conflict = {"term": "Hb", "plain": "other definition"}
    for records in ([record, conflict], [conflict, record]):
        assert Glossary(records).lookup("Hb") is None
    assert Glossary([record]).lookup("ЛПВП") is None
    assert retriever.get_context_with_materials(["АЛТ (АСТ)", "Глюкоза (Hb)"]) == ("", [])


def test_readiness_does_not_expose_exception_details(monkeypatch, caplog):
    def broken():
        raise ValueError("private detail")

    monkeypatch.setattr(retriever, "_get_glossary", broken)
    result = retriever.index_status()
    assert not result["ready"]
    assert "private detail" not in repr(result) + caplog.text


def test_frozen_queries_are_well_formed_and_have_no_wrong_lexical_matches():
    groups = json.loads(CASES.read_text(encoding="utf-8"))
    glossary = Glossary(load_records())
    queries = set()
    hits = 0
    for rows in groups.values():
        for query, expected in rows.items():
            assert query not in queries
            queries.add(query)
            if expected is not None:
                assert glossary.lookup(expected)["term"] == expected
            match = glossary.lookup(query)
            if match:
                assert match["term"] == expected
                hits += 1
    assert len(queries) == 68
    assert hits >= 38
