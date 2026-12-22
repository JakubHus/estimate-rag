"""Klient modelu embeddingów."""

from collections.abc import Sequence

from openai import OpenAI

from estimate_rag.config import Settings


def create_client(settings: Settings) -> OpenAI:
    """Tworzy klienta API na podstawie ustawień (brak konfiguracji to błąd)."""
    api_key = settings.llm_api_key.get_secret_value()
    if not settings.llm_base_url or not api_key:
        raise ValueError(
            "Brak LLM_BASE_URL lub LLM_API_KEY. "
            "Uzupełnij plik .env (wzór: .env.example)."
        )
    return OpenAI(base_url=settings.llm_base_url, api_key=api_key)


def embed_texts(
    client: OpenAI, model: str, texts: Sequence[str], batch_size: int = 64
) -> list[list[float]]:
    """Zamienia teksty na wektory."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        response = client.embeddings.create(model=model, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(item.embedding for item in ordered)
    return vectors
