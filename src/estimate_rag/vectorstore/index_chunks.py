"""Zapisuje chunki wraz z wektorami do bazy Qdrant."""

import argparse
from pathlib import Path

from estimate_rag.config import get_settings
from estimate_rag.models import EmbeddedChunk
from estimate_rag.vectorstore.store import (
    create_qdrant_client,
    ensure_collection,
    upsert_chunks,
)


def read_embedded_chunks(path: Path) -> list[EmbeddedChunk]:
    """Wczytuje chunki z wektorami z pliku JSONL."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EmbeddedChunk.model_validate_json(line) for line in lines if line.strip()]


def main(argv: list[str] | None = None) -> None:
    """Indeksuje wszystkie chunki z pliku w kolekcji Qdrant."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.processed_dir / "embedded_chunks.jsonl",
        help="plik JSONL z embed-chunks (domyślnie embedded_chunks.jsonl)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="usuń kolekcję i utwórz ją od nowa (czyści też nieaktualne wpisy)",
    )
    args = parser.parse_args(argv)

    chunks = read_embedded_chunks(args.input)
    if not chunks:
        parser.error(f"Plik {args.input} nie zawiera chunków.")

    client = create_qdrant_client(settings)
    try:
        collection = settings.qdrant_collection
        try:
            ensure_collection(
                client, collection, len(chunks[0].vector), recreate=args.recreate
            )
        except ValueError as error:
            parser.error(str(error))
        upsert_chunks(client, collection, chunks)
        total = client.count(collection_name=collection).count
    finally:
        client.close()
    print(f"Zindeksowano {len(chunks)} chunków; w kolekcji '{collection}': {total}.")


if __name__ == "__main__":
    main()
