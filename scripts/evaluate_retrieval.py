"""Reproduce the term retrieval comparison locally without patient data."""

import argparse
import json
from pathlib import Path

from backend.rag.lexical import Glossary, load_records

CASES = Path(__file__).resolve().parents[1] / "evaluation/retrieval.json"


def dense_top1(records, queries, model_dir):
    """Exact squared L2 over definition embeddings, without a Chroma index."""
    if not model_dir.is_dir():
        raise ValueError("Provide a local sentence-transformers snapshot directory")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    model = SentenceTransformer(str(model_dir.resolve()), device="cpu")
    docs = model.encode([r["plain"] for r in records], show_progress_bar=False)
    vectors = model.encode(queries, show_progress_bar=False)
    return [records[((docs - q) ** 2).sum(axis=1).argmin()]["term"] for q in vectors]


def report(name, cases, predictions, details):
    correct = returned = positives = false_hits = 0
    scores = {}
    for (group, query, expected), result in zip(cases, predictions, strict=True):
        hits, n = scores.get(group, (0, 0))
        scores[group] = hits + (result == expected), n + 1
        positives += expected is not None
        returned += result is not None
        correct += result is not None and result == expected
        false_hits += expected is None and result is not None
        if details and result != expected:
            print(f"{name}: {query!r} -> {result!r} (expected {expected!r})")
    print(name, *(f"{group}={hits}/{n}" for group, (hits, n) in scores.items()))
    print(f"  hit@1={correct}/{positives}  precision={correct}/{returned}"
          f"  false hits={false_hits}/{len(cases) - positives}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local snapshot for optional dense baseline")
    parser.add_argument("--details", action="store_true", help="List errors and abstentions")
    args = parser.parse_args()
    groups = json.loads(CASES.read_text(encoding="utf-8"))
    cases = [(group, q, term) for group, rows in groups.items() for q, term in rows.items()]
    queries = [q for _, q, _ in cases]
    records = load_records()
    labels = {r["term"].strip().casefold(): r["term"] for r in records}
    missing = {term for _, _, term in cases if term} - set(labels.values())
    if missing:
        raise ValueError(f"Missing target terms in corpus: {sorted(missing)}")
    print(f"{len(records)} glossary entries, {len(cases)} queries")
    exact = [labels.get(q.strip().casefold()) for q in queries]
    report("exact", cases, exact, args.details)
    glossary = Glossary(records)
    matches = [glossary.lookup(q) for q in queries]
    report("lexical", cases, [m["term"] if m else None for m in matches], args.details)
    if args.model_dir:
        report("dense", cases, dense_top1(records, queries, args.model_dir), args.details)


if __name__ == "__main__":
    main()
