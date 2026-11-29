import os
import time
from collections import deque
from hmac import compare_digest
from pathlib import Path
from typing import Annotated

from fastapi import Header, HTTPException
from fastapi.security.utils import get_authorization_scheme_param

from app.engine import BiomedicalAIEngine
from app.models import ChatRequest
from app.utils import process_pdf

SAMPLE_MANUALS = Path(__file__).resolve().parents[1] / "sample_manuals"
MAX_REQUESTS_PER_DAY = 120
MAX_REQUESTS_PER_MINUTE = 20
MAX_SESSION_REQUESTS_PER_MINUTE = 6
_requests: deque[tuple[float, str]] = deque()


def demo_enabled() -> bool:
    return os.getenv("DEMO_MODE") == "1"


def preload_sample_manuals(engine: BiomedicalAIEngine) -> None:
    manuals = sorted(SAMPLE_MANUALS.glob("*.pdf"))
    if not manuals:
        raise RuntimeError("Demo sample manuals are missing.")
    for pdf in manuals:
        engine.update_vector_store(process_pdf(pdf.read_bytes(), pdf.name))


async def require_admin(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    if not demo_enabled():
        return
    expected = os.getenv("DEMO_ADMIN_TOKEN")
    scheme, token = get_authorization_scheme_param(authorization)
    if not expected or scheme.lower() != "bearer" or not compare_digest(token.encode(), expected.encode()):
        raise HTTPException(
            status_code=401,
            detail="Administrator access is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def limit_demo_chat(request: ChatRequest) -> None:
    if not demo_enabled():
        return
    now = time.monotonic()
    while _requests and now - _requests[0][0] >= 86400:
        _requests.popleft()
    if len(_requests) >= MAX_REQUESTS_PER_DAY:
        raise HTTPException(status_code=429, detail="The demo has reached its daily chat limit.")

    recent_sessions = [session for timestamp, session in _requests if now - timestamp < 60]
    if (len(recent_sessions) >= MAX_REQUESTS_PER_MINUTE
            or recent_sessions.count(request.session_id) >= MAX_SESSION_REQUESTS_PER_MINUTE):
        raise HTTPException(
            status_code=429,
            detail="The demo is receiving too many questions. Try again in a minute.",
            headers={"Retry-After": "60"},
        )
    _requests.append((now, request.session_id))
