"""Retrieve definitions and source metadata from the same matching records."""

import logging
from functools import lru_cache
from urllib.parse import urlsplit

from backend.config import settings
from backend.rag.lexical import Glossary, load_records

logger = logging.getLogger(__name__)

COLLECTION_NAME = "medical_glossary"


@lru_cache(maxsize=1)
def _get_glossary() -> Glossary:
    return Glossary(load_records())


@lru_cache(maxsize=1)
def _get_collection():
    """Load optional Chroma dependencies only in vector mode."""
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
    collection = client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=embed_fn)
    if collection.count() == 0:
        from backend.rag.build_index import build_index

        build_index()
    return collection


def get_context(terms: list[str], top_k: int = 5) -> str:
    """Keep the original text-only interface for existing callers."""
    context, _ = get_context_with_materials(terms, top_k)
    return context


def _matches(terms: list[str], top_k: int):
    if settings.rag_mode == "lexical":
        glossary = _get_glossary()
        for label in terms:
            if entry := glossary.lookup(label):
                yield entry["plain"], entry
        return

    collection = _get_collection()
    count = collection.count()
    if count == 0:
        logger.warning("Collection is empty — returning no RAG context.")
        return

    results = collection.query(
        query_texts=terms,
        n_results=min(top_k, count),
    )
    for docs, metas in zip(results["documents"], results["metadatas"]):
        yield from zip(docs, metas)


def _source_url(url) -> str | None:
    if not isinstance(url, str):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
            return None
        parsed.port  # Reject a malformed port without dropping the entry.
    except ValueError:
        return None
    return url


def get_context_with_materials(
    terms: list[str], top_k: int = 5, *, reference_only: bool = False
) -> tuple[str, list[dict]]:
    """Return at most one exact match or top_k vector neighbors per label."""
    if not terms or top_k <= 0:
        return "", []
    context_parts: list[str] = []
    materials: list[dict] = []
    seen: set[str] = set()

    for doc, meta in _matches(terms, top_k):
        term_name = meta.get("term", "")
        if not term_name or term_name in seen:
            continue
        seen.add(term_name)

        if reference_only:
            summary = " ".join(doc.split())
            if len(summary) > 320:
                prefix = summary[:320]
                summary = (prefix.rsplit(" ", 1)[0] if " " in prefix else prefix) + "…"
            context_parts.append(f"{term_name} — {summary}")
        else:
            entry = f"**{term_name}**: {doc}"
            if unit := meta.get("unit"):
                entry += f"\n  - Единицы измерения: {unit}"
            if ref := meta.get("reference_range"):
                entry += f"\n  - Референсные значения: {ref}"
            context_parts.append(entry)
        source = meta.get("source")
        materials.append({
            "term": term_name,
            "source": source if isinstance(source, str) and source.strip() else None,
            "source_url": _source_url(meta.get("source_url")),
        })

    return "\n\n".join(context_parts), materials


def index_status() -> dict:
    """Used by /health/ready to report RAG state."""
    try:
        count = _get_glossary().size if settings.rag_mode == "lexical" else _get_collection().count()
    except Exception as exc:
        logger.error("Glossary unavailable: %s", type(exc).__name__)
        count = 0
    return {"collection": COLLECTION_NAME, "mode": settings.rag_mode, "terms": count, "ready": count > 0}
