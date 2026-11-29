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

from app.demo import demo_enabled, limit_demo_chat, preload_sample_manuals, require_admin
from app.engine import BiomedicalAIEngine, ManualConflict
from app.models import ChatRequest, ChatResponse
from app.utils import process_pdf

logger = logging.getLogger(__name__)
ManualFile = Annotated[UploadFile, WithJsonSchema({"type": "string", "format": "binary"})]
NDJSON = "application/x-ndjson"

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
    return {"status": "healthy", "service": "biomedical-ai"}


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
