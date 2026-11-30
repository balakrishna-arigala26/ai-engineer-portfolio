import asyncio
import time
from dataclasses import dataclass, field
from threading import Lock
from uuid import uuid4

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

PREFIX = "session-pdf:"
MANUAL_TTL_SECONDS = 30 * 60
MAX_ACTIVE_MANUALS = 32


class SessionManualLimit(Exception):
    pass


@dataclass
class SessionManual:
    name: str
    retriever: BM25Retriever
    selector: str = field(default_factory=lambda: PREFIX + uuid4().hex)
    expires_at: float = field(default_factory=lambda: time.monotonic() + MANUAL_TTL_SECONDS)
    history: list[HumanMessage | AIMessage] = field(default_factory=list)
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionManuals:
    def __init__(self):
        self._manuals: dict[str, SessionManual] = {}
        self._lock = Lock()

    def _expire_manuals(self):
        now = time.monotonic()
        expired = [session for session, manual in self._manuals.items() if manual.expires_at <= now]
        for session in expired:
            del self._manuals[session]

    def get(self, session_id: str) -> SessionManual | None:
        with self._lock:
            self._expire_manuals()
            return self._manuals.get(session_id)

    def put(self, session_id: str, name: str, chunks: list[Document]) -> SessionManual:
        manual = SessionManual(name, BM25Retriever.from_documents(chunks, k=4))
        with self._lock:
            self._expire_manuals()
            if session_id not in self._manuals and len(self._manuals) >= MAX_ACTIVE_MANUALS:
                raise SessionManualLimit
            self._manuals[session_id] = manual
        return manual

    def remove(self, session_id: str):
        with self._lock:
            self._expire_manuals()
            self._manuals.pop(session_id, None)
