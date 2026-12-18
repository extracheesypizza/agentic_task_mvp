"""Bound and validate an upload before starting the local analysis pipeline."""

import asyncio
import logging
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from openai import APITimeoutError, OpenAIError
from PIL import UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException

from backend.config import settings
from backend.rag.retriever import get_context_with_materials
from backend.services.explainer import explain
from backend.services.extractor import extract_structured
from backend.services.ocr import extract_text_from_image
from backend.services.safety import sanitize

logger = logging.getLogger(__name__)
FORM_OVERHEAD = 16 * 1024
FORM_TIMEOUT_SECONDS = 30
MAX_OCR_CHARS = 12_000
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/jpg": "JPEG"}
_slots = BoundedSemaphore(settings.max_concurrent_analyses)


async def _bounded_upload(request: Request) -> Request:
    """FastAPI otherwise parses and spools the entire form before analyze runs."""
    limit = settings.max_upload_size_mb * 1024 * 1024 + FORM_OVERHEAD
    try:
        length = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise HTTPException(400, "Некорректный размер запроса.") from None
    if length > limit:
        raise HTTPException(413, "Слишком большой запрос.")
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if length < 0 or media_type != "multipart/form-data":
        raise HTTPException(400, "Загрузите один файл в формате PNG или JPEG.")

    received = 0

    async def receive():
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > limit:
            # Starlette closes partial temporary files on MultiPartException.
            raise MultiPartException("Request too large")
        return message

    bounded = Request(request.scope, receive)
    try:
        # Cache the form on the same Request FastAPI will validate and close.
        async with asyncio.timeout(FORM_TIMEOUT_SECONDS):
            await bounded.form(max_files=1, max_fields=0)
    except TimeoutError:
        raise HTTPException(408, "Истекло время загрузки. Повторите попытку.") from None
    except (StarletteHTTPException, ValueError):
        if received > limit:
            raise HTTPException(413, "Слишком большой запрос.") from None
        raise HTTPException(400, "Загрузите один файл в формате PNG или JPEG.") from None
    return bounded


class UploadRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def limited(request: Request) -> Response:
            if not _slots.acquire(blocking=False):
                raise HTTPException(429, "Сервис занят. Повторите попытку позже.")
            try:
                upload = await _bounded_upload(request)
                response = await handle(upload)
                response.headers["Cache-Control"] = "no-store"
                return response
            except (StarletteHTTPException, RequestValidationError):
                raise
            except Exception as exc:
                # Provider exceptions and their tracebacks can include document text.
                logger.error("Analysis failed: %s", type(exc).__name__)
                raise HTTPException(500, "Не удалось обработать документ.") from None
            finally:
                _slots.release()

        return limited


router = APIRouter(route_class=UploadRoute)


@router.post("/api/analyze")
async def analyze(file: UploadFile = File(...), mode: Literal["explanation", "reference"] = "explanation"):
    expected_format = FORMATS.get((file.content_type or "").lower())
    if not expected_format:
        raise HTTPException(400, "Загрузите изображение PNG или JPEG.")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    image_bytes = await file.read(max_bytes + 1)
    await file.close()
    if len(image_bytes) > max_bytes:
        raise HTTPException(413, f"Файл превышает лимит {settings.max_upload_size_mb} МБ.")

    try:
        raw_text = await run_in_threadpool(
            extract_text_from_image, image_bytes, lang=settings.tesseract_lang, expected_format=expected_format
        )
    except UnidentifiedImageError:
        raise HTTPException(422, "Нужен корректный PNG или JPEG до 16 Мп и 8192 пикселей по каждой стороне.")
    except Exception as e:
        logger.error("OCR failed: %s", type(e).__name__)
        raise HTTPException(503, "Не удалось выполнить распознавание текста.")
    del image_bytes

    if len(raw_text.strip()) < 20:
        raise HTTPException(422, "Не удалось прочитать текст. Попробуйте более чёткое фото.")
    if len(raw_text) > MAX_OCR_CHARS:
        raise HTTPException(422, "Слишком много текста. Загрузите фрагмент документа.")

    try:
        structured = await run_in_threadpool(extract_structured, raw_text)
    except ValueError:
        raise HTTPException(502, "Модель не смогла извлечь данные. Повторите попытку.")
    except APITimeoutError:
        logger.warning("Extraction model timed out")
        raise HTTPException(504, "Модель не успела извлечь данные.") from None
    except (RuntimeError, OpenAIError):
        logger.warning("Extraction model service unavailable")
        raise HTTPException(503, "Модель недоступна. Повторите попытку позже.")

    if structured.get("document_type") == "unreadable":
        raise HTTPException(422, "Не удалось распознать документ. Попробуйте более чёткое фото.")

    terms = [f["parameter"] for f in structured.get("findings", []) if f.get("parameter")]
    try:
        options = {"reference_only": True} if mode == "reference" else {}
        rag_context, retrieved_materials = (
            await run_in_threadpool(get_context_with_materials, terms, **options) if terms else ("", [])
        )
    except Exception as e:
        logger.error("Reference retrieval failed: %s", type(e).__name__)
        raise HTTPException(503, "Справочник недоступен. Повторите попытку позже.")

    if mode == "reference":
        return {
            "structured": structured,
            "explanation": sanitize(rag_context or "В справочнике нет совпадений с извлечёнными терминами."),
            "retrieved_materials": retrieved_materials,
        }

    try:
        explanation = await run_in_threadpool(explain, structured, rag_context)
    except ValueError:
        raise HTTPException(502, "Модель не смогла составить объяснение. Повторите попытку.")
    except APITimeoutError:
        logger.warning("Explanation model timed out")
        raise HTTPException(504, "Модель не успела составить объяснение.") from None
    except (RuntimeError, OpenAIError):
        logger.warning("Explanation model service unavailable")
        raise HTTPException(503, "Модель недоступна. Повторите попытку позже.")

    if not isinstance(explanation, str) or not explanation.strip():
        raise HTTPException(502, "Модель вернула пустой ответ. Повторите попытку.")

    return {
        "structured": structured,
        "explanation": sanitize(explanation),
        "retrieved_materials": retrieved_materials,
    }
