"""Warstwa dostępu do bazy wektorowej Qdrant."""

from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointGroup,
    PointStruct,
    ScoredPoint,
    VectorParams,
)

from estimate_rag.config import Settings
from estimate_rag.models import EmbeddedChunk

GUIDELINE = "guideline"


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


def _to_filter(filters: dict[str, str] | None) -> Filter:
    """Zamienia słownik pole -> wartość na filtr Qdrant (wszystkie warunki naraz).

    Zawsze pomija chunki wytycznych szablonu, bo nie są częścią żadnej wyceny.
    """
    must = [
        FieldCondition(key=key, match=MatchValue(value=value))
        for key, value in (filters or {}).items()
    ]
    return Filter(
        must=must or None,
        must_not=[FieldCondition(key="chunk_type", match=MatchValue(value=GUIDELINE))],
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


def search_chunk_groups(
    client: QdrantClient,
    collection: str,
    vector: Sequence[float],
    *,
    limit: int = 5,
    per_group: int = 2,
    filters: dict[str, str] | None = None,
) -> list[PointGroup]:
    """Zwraca najbliższe wyceny: grupy chunków z jednego pliku, najlepsze pierwsze."""
    response = client.query_points_groups(
        collection_name=collection,
        query=list(vector),
        group_by="source_file",
        query_filter=_to_filter(filters),
        limit=limit,
        group_size=per_group,
        with_payload=True,
    )
    return response.groups


def get_total_hours(
    client: QdrantClient, collection: str, source_files: Sequence[str]
) -> dict[str, float]:
    """Zwraca sumę godzin każdej wyceny, odczytaną z jej chunka podsumowania."""
    if not source_files:
        return {}
    records, _ = client.scroll(
        collection_name=collection,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="chunk_type", match=MatchValue(value="summary")),
                FieldCondition(
                    key="source_file", match=MatchAny(any=list(source_files))
                ),
            ]
        ),
        limit=len(source_files),
        with_payload=True,
    )
    return {
        record.payload["source_file"]: record.payload["hours"]
        for record in records
        if record.payload
    }


def get_chunk_texts(
    client: QdrantClient,
    collection: str,
    source_files: Sequence[str],
    chunk_types: Sequence[str],
) -> dict[str, dict[str, str]]:
    """Zwraca teksty chunków danych rodzajów: plik wyceny -> rodzaj -> tekst."""
    if not source_files:
        return {}
    records, _ = client.scroll(
        collection_name=collection,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="chunk_type", match=MatchAny(any=list(chunk_types))),
                FieldCondition(
                    key="source_file", match=MatchAny(any=list(source_files))
                ),
            ]
        ),
        limit=len(source_files) * len(chunk_types),
        with_payload=True,
    )
    texts: dict[str, dict[str, str]] = {}
    for record in records:
        payload = record.payload or {}
        per_file = texts.setdefault(payload["source_file"], {})
        per_file[payload["chunk_type"]] = payload["text"]
    return texts


def list_summaries(client: QdrantClient, collection: str) -> list[dict[str, Any]]:
    """Zwraca dane chunków podsumowania wszystkich wycen w kolekcji."""
    payloads: list[dict[str, Any]] = []
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="chunk_type", match=MatchValue(value="summary"))
                ]
            ),
            limit=100,
            offset=offset,
            with_payload=True,
        )
        payloads.extend(record.payload for record in records if record.payload)
        if offset is None:
            return sorted(payloads, key=lambda payload: payload["source_file"])


def search_guidelines(
    client: QdrantClient, collection: str, vector: Sequence[float], *, limit: int = 3
) -> list[ScoredPoint]:
    """Zwraca wytyczne szablonu najbliższe wektorowi."""
    response = client.query_points(
        collection_name=collection,
        query=list(vector),
        query_filter=Filter(
            must=[FieldCondition(key="chunk_type", match=MatchValue(value=GUIDELINE))]
        ),
        limit=limit,
        with_payload=True,
    )
    return response.points


def merge_groups(
    group_lists: Sequence[Sequence[PointGroup]], limit: int
) -> list[PointGroup]:
    """Łączy wyniki kilku zapytań: dla każdej wyceny zostaje lepsza grupa."""
    best: dict[str, PointGroup] = {}
    for groups in group_lists:
        for group in groups:
            key = str(group.id)
            if key not in best or group.hits[0].score > best[key].hits[0].score:
                best[key] = group
    ranked = sorted(best.values(), key=lambda g: g.hits[0].score, reverse=True)
    return ranked[:limit]


def merge_points(
    point_lists: Sequence[Sequence[ScoredPoint]], limit: int
) -> list[ScoredPoint]:
    """Łączy wyniki kilku zapytań: dla każdego punktu zostaje lepszy wynik."""
    best: dict[str, ScoredPoint] = {}
    for points in point_lists:
        for point in points:
            key = str(point.id)
            if key not in best or point.score > best[key].score:
                best[key] = point
    return sorted(best.values(), key=lambda p: p.score, reverse=True)[:limit]
