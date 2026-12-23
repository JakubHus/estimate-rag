"""Warstwa dostępu do bazy wektorowej Qdrant."""

from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

from estimate_rag.config import Settings
from estimate_rag.models import EmbeddedChunk


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Tworzy klienta: serwer (gdy podano QDRANT_URL) albo baza lokalna na dysku."""
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    settings.qdrant_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_dir))


def ensure_collection(
    client: QdrantClient, name: str, vector_size: int, *, recreate: bool = False
) -> None:
    """Tworzy kolekcję, jeśli jej nie ma. Sprawdza zgodność wymiaru wektorów."""
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        return
    existing_size = client.get_collection(name).config.params.vectors.size
    if existing_size != vector_size:
        raise ValueError(
            f"Kolekcja '{name}' ma wektory o wymiarze {existing_size}, a nowe mają "
            f"{vector_size}. Uruchom ponownie z opcją --recreate."
        )


def upsert_chunks(
    client: QdrantClient,
    collection: str,
    chunks: Sequence[EmbeddedChunk],
    batch_size: int = 128,
) -> None:
    """Zapisuje chunki do kolekcji. To samo chunk_id nadpisuje poprzedni wpis."""
    for start in range(0, len(chunks), batch_size):
        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=chunk.vector,
                payload=chunk.model_dump(mode="json", exclude={"vector"}),
            )
            for chunk in chunks[start : start + batch_size]
        ]
        client.upsert(collection_name=collection, points=points)


def _to_filter(filters: dict[str, str] | None) -> Filter | None:
    """Zamienia słownik pole -> wartość na filtr Qdrant (wszystkie warunki naraz)."""
    if not filters:
        return None
    return Filter(
        must=[
            FieldCondition(key=key, match=MatchValue(value=value))
            for key, value in filters.items()
        ]
    )


def search_chunks(
    client: QdrantClient,
    collection: str,
    vector: Sequence[float],
    *,
    limit: int = 5,
    filters: dict[str, str] | None = None,
) -> list[ScoredPoint]:
    """Zwraca chunki najbliższe wektorowi, a filters to dokładne dopasowania pól."""
    response = client.query_points(
        collection_name=collection,
        query=list(vector),
        limit=limit,
        with_payload=True,
    )
    return response.points
