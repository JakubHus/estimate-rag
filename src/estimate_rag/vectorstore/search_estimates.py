"""Wyszukuje w bazie Qdrant fragmenty wycen najbardziej podobne do pytania."""

import argparse
import textwrap

from qdrant_client.models import ScoredPoint

from estimate_rag.config import get_settings
from estimate_rag.embeddings.client import create_client, embed_texts
from estimate_rag.languages import Language
from estimate_rag.models import ChunkType
from estimate_rag.vectorstore.store import create_qdrant_client, search_chunks

TYPE_LABELS = {
    ChunkType.OVERVIEW: "opis projektu",
    ChunkType.STEP: "krok",
    ChunkType.SUMMARY: "podsumowanie",
}


def format_hit(rank: int, point: ScoredPoint, preview_chars: int = 220) -> str:
    """Składa czytelny opis jednego trafienia: podobieństwo, źródło i fragment."""
    payload = point.payload or {}
    label = TYPE_LABELS[ChunkType(payload["chunk_type"])]
    place = f"plik: {payload['source_file']}, arkusz: {payload['sheet']}"
    if payload.get("row") is not None:
        place += f", wiersz: {payload['row']}"
    text = " ".join(payload["text"].split())
    preview = textwrap.shorten(text, width=preview_chars, placeholder="…")
    return (
        f"{rank}. [{point.score:.3f}] {label} | "
        f"{payload['client']} — {payload['process_name']}\n"
        f"   {place}\n"
        f"   {preview}"
    )


def main(argv: list[str] | None = None) -> None:
    """Zamienia pytanie na wektor i wypisuje najbliższe fragmenty wycen."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", help="pytanie lub opis szukanego procesu")
    parser.add_argument("--limit", type=int, default=5, help="liczba wyników (5)")
    parser.add_argument(
        "--type",
        choices=[chunk_type.value for chunk_type in ChunkType],
        help="szukaj tylko fragmentów tego rodzaju",
    )
    parser.add_argument(
        "--language",
        choices=[language.value for language in Language],
        help="szukaj tylko w wycenach w tej wersji językowej",
    )
    parser.add_argument("--client", help="dokładna nazwa klienta (jak w arkuszu)")
    args = parser.parse_args(argv)

    if not settings.llm_embedding_model:
        parser.error("Brak LLM_EMBEDDING_MODEL w pliku .env.")
    try:
        llm = create_client(settings)
    except ValueError as error:
        parser.error(str(error))

    filters = {
        key: value
        for key, value in (
            ("chunk_type", args.type),
            ("language", args.language),
            ("client", args.client),
        )
        if value
    }
    [vector] = embed_texts(llm, settings.llm_embedding_model, [args.query])

    store = create_qdrant_client(settings)
    try:
        points = search_chunks(
            store, settings.qdrant_collection, vector, limit=args.limit, filters=filters
        )
    finally:
        store.close()

    if not points:
        print("Brak wyników. Sprawdź filtry albo czy uruchomiono index-chunks.")
        return
    print("\n\n".join(format_hit(rank, p) for rank, p in enumerate(points, 1)))


if __name__ == "__main__":
    main()
