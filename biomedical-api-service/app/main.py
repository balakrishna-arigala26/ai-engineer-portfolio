import logging
from functools import lru_cache
from typing import Annotated

import fitz
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import WithJsonSchema

from app.engine import BiomedicalAIEngine, ManualConflict
from app.models import ChatRequest, ChatResponse
from app.utils import process_pdf

logger = logging.getLogger(__name__)
ManualFile = Annotated[UploadFile, WithJsonSchema({"type": "string", "format": "binary"})]

app = FastAPI(title="Biomedical Equipment AI Assistant", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache
def _build_engine():
    return BiomedicalAIEngine()


async def get_ai_engine():
    return _build_engine()


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "biomedical-ai"}


@app.get("/manuals")
def list_manuals(engine: BiomedicalAIEngine = Depends(get_ai_engine)) -> list[str]:
    return engine.list_manuals()


@app.post("/ask", response_model=ChatResponse)
async def ask_biomedical_ai(
    request: ChatRequest,
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
):
    try:
        return await engine.answer_question(request.question, request.session_id, request.manual)
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=502, detail="Could not answer the question.") from exc


@app.post("/ask-stream")
async def ask_biomedical_ai_stream(
    request: ChatRequest,
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
):
    return StreamingResponse(
        engine.stream_question(request.question, request.session_id, request.manual),
        media_type="text/plain",
    )


@app.post("/upload-manuals")
async def upload_multiple_manuals(
    files: Annotated[list[ManualFile], File(...)],
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
):
    manuals = []
    for file in files:
        filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=422, detail="Upload PDF manuals.")
        try:
            chunks = await run_in_threadpool(process_pdf, await file.read(), filename)
        except (fitz.FileDataError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Could not read {filename}.") from exc
        if not chunks:
            raise HTTPException(status_code=422, detail=f"No searchable text in {filename}.")
        manuals.append((filename, chunks))

    indexed = []
    for filename, chunks in manuals:
        try:
            await run_in_threadpool(engine.update_vector_store, chunks)
        except ManualConflict as exc:
            raise HTTPException(status_code=409, detail=f"{filename}: {exc}") from exc
        except Exception as exc:
            logger.exception("Manual indexing failed")
            raise HTTPException(status_code=502, detail=f"Could not index {filename}.") from exc
        indexed.append(filename)

    return {
        "message": f"Successfully processed {len(indexed)} manuals",
        "manuals": indexed,
    }
