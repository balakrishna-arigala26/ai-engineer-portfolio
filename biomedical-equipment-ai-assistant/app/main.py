import json
import logging
from contextlib import aclosing, asynccontextmanager
from functools import lru_cache
from typing import Annotated

import fitz
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import WithJsonSchema

from app.demo import (
    demo_enabled,
    limit_demo_chat,
    limit_session_upload,
    preload_sample_manuals,
    require_admin,
    require_demo_session,
)
from app.engine import BiomedicalAIEngine, ManualConflict
from app.models import ChatRequest, ChatResponse
from app.session_manuals import SessionManualLimit
from app.utils import PDFPageLimit, process_pdf

logger = logging.getLogger(__name__)
ManualFile = Annotated[UploadFile, WithJsonSchema({"type": "string", "format": "binary"})]
NDJSON = "application/x-ndjson"
MAX_SAMPLE_BYTES = 2 * 1024 * 1024
MAX_SAMPLE_PAGES = 10
MAX_SAMPLE_CHUNKS = 32

@lru_cache
def _build_engine():
    return BiomedicalAIEngine()


async def get_ai_engine():
    return _build_engine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if demo_enabled():
        await run_in_threadpool(lambda: preload_sample_manuals(_build_engine()))
    yield


app = FastAPI(title="Biomedical Equipment AI Assistant", version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "biomedical-ai", "version": "1.0.0"}


@app.get("/manuals")
def list_manuals(engine: BiomedicalAIEngine = Depends(get_ai_engine)) -> list[str]:
    return engine.list_manuals()


@app.post("/ask", response_model=ChatResponse, dependencies=[Depends(limit_demo_chat)])
async def ask_biomedical_ai(
    request: ChatRequest,
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
):
    try:
        return await engine.answer_question(request.question, request.session_id, request.manual)
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=502, detail="Could not answer the question.") from exc


@app.post("/ask-stream", dependencies=[Depends(limit_demo_chat)])
async def ask_biomedical_ai_stream(
    request: ChatRequest,
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
    accept: Annotated[str, Header()] = "",
):
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    if NDJSON in {part.partition(";")[0].strip().lower() for part in accept.split(",")}:
        async def events():
            try:
                async with aclosing(engine.stream_answer(
                    request.question, request.session_id, request.manual,
                )) as stream:
                    async for event in stream:
                        if isinstance(event, str):
                            yield json.dumps({"type": "delta", "text": event}) + "\n"
                        else:
                            yield json.dumps({"type": "final", "response": event.model_dump()}) + "\n"
            except Exception:
                logger.exception("Chat stream failed")
                yield json.dumps({"type": "error", "message": "The answer stream failed. Try again."}) + "\n"

        return StreamingResponse(events(), media_type=NDJSON, headers=headers)
    return StreamingResponse(
        engine.stream_question(request.question, request.session_id, request.manual),
        media_type="text/plain",
        headers=headers,
    )


@app.get("/admin/access", dependencies=[Depends(require_admin)])
def admin_access():
    return {"authorized": True}


@app.get("/session-manual")
async def get_session_manual(
    session_id: str = Depends(require_demo_session),
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
):
    manual = engine.session_manuals.get(session_id)
    return {"id": manual.selector, "name": manual.name} if manual else None


@app.post("/session-manual")
async def upload_session_manual(
    file: Annotated[ManualFile, File(...)],
    session_id: str = Depends(require_demo_session),
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
):
    limit_session_upload(session_id)
    name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Upload a sample PDF.")
    data = await file.read(MAX_SAMPLE_BYTES + 1)
    if len(data) > MAX_SAMPLE_BYTES:
        raise HTTPException(status_code=413, detail="Sample PDFs must be 2 MB or smaller.")
    try:
        chunks = await run_in_threadpool(process_pdf, data, name, max_pages=MAX_SAMPLE_PAGES)
    except PDFPageLimit as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Could not read the sample PDF.") from exc
    if not chunks:
        raise HTTPException(status_code=422, detail="The sample PDF needs searchable text.")
    if len(chunks) > MAX_SAMPLE_CHUNKS:
        raise HTTPException(status_code=422, detail="The sample PDF contains too much text.")
    try:
        manual = await run_in_threadpool(engine.session_manuals.put, session_id, name, chunks)
    except SessionManualLimit as exc:
        raise HTTPException(status_code=429, detail="The demo has reached its active sample limit.") from exc
    return {"id": manual.selector, "name": manual.name}


@app.delete("/session-manual", status_code=204)
async def delete_session_manual(
    session_id: str = Depends(require_demo_session),
    engine: BiomedicalAIEngine = Depends(get_ai_engine),
):
    engine.session_manuals.remove(session_id)


@app.post("/upload-manuals", dependencies=[Depends(require_admin)])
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
