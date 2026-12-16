"""Separate liveness from current dependency readiness."""

import subprocess

from fastapi import APIRouter, Response

from backend.config import settings
from backend.rag.retriever import index_status
from backend.services.llm_client import models_available

router = APIRouter(tags=["health"])


def ocr_available() -> bool:
    try:
        result = subprocess.run(
            ["tesseract", "--list-langs"], timeout=3, capture_output=True, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    languages = set(result.stdout.decode(errors="replace").splitlines())
    return set(settings.tesseract_lang.split("+")) <= languages


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/health/ready")
def readiness(response: Response):
    rag = index_status()
    llm = models_available()
    ocr = ocr_available()
    ready = bool(rag["ready"] and llm and ocr)
    response.status_code = 200 if ready else 503
    response.headers["Cache-Control"] = "no-store"
    return {
        "status": "ready" if ready else "degraded",
        "rag": rag,
        "llm": llm,
        "ocr": ocr,
        "extraction_model": settings.model_extraction,
        "explanation_model": settings.model_explanation,
    }
