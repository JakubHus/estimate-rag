"""Aplikacja FastAPI: endpoint /api/ask zwracający odpowiedź i źródła."""

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.responses import Response
from starlette.types import Scope

from estimate_rag.config import get_settings
from estimate_rag.embeddings.client import create_client
from estimate_rag.rag.answer import Answer, answer_question
from estimate_rag.rag.conversation import Turn
from estimate_rag.vectorstore.store import create_qdrant_client

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class RevalidatedStaticFiles(StaticFiles):
    """Pliki strony: przeglądarka przy każdym wejściu sprawdza, czy są aktualne."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


class AskRequest(BaseModel):
    """Pytanie użytkownika wysyłane z interfejsu."""

    question: str = Field(min_length=3, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Przy starcie otwiera klienta modelu i bazę, przy zamknięciu zwalnia bazę."""
    settings = get_settings()
    if not settings.llm_embedding_model or not settings.llm_chat_model:
        raise RuntimeError("Brak LLM_EMBEDDING_MODEL lub LLM_CHAT_MODEL w pliku .env.")
    app.state.settings = settings
    app.state.llm = create_client(settings)
    app.state.store = create_qdrant_client(settings)
    # local Qdrant is not built for parallel use, so requests are served one by one
    app.state.lock = threading.Lock()
    try:
        yield
    finally:
        app.state.store.close()


def create_app() -> FastAPI:
    """Buduje aplikację z endpointami API."""
    app = FastAPI(title="Asystent wycen", lifespan=lifespan)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Sprawdzenie, że serwer działa."""
        return {"status": "ok"}

    @app.post("/api/ask")
    def ask(payload: AskRequest, request: Request) -> Answer:
        """Odpowiada na pytanie o wyceny na podstawie bazy i modelu."""
        state = request.app.state
        try:
            with state.lock:
                return answer_question(
                    payload.question,
                    history=payload.history,
                    settings=state.settings,
                    llm=state.llm,
                    store=state.store,
                )
        except openai.OpenAIError as error:
            raise HTTPException(
                status_code=502, detail=f"Błąd połączenia z modelem: {error}"
            ) from error

    app.mount("/", RevalidatedStaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
