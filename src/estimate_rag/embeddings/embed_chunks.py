"""Zamienia chunki wycen na wektory i zapisuje je do pliku JSONL."""

import argparse
from pathlib import Path

from estimate_rag.config import get_settings
from estimate_rag.embeddings.client import create_client, embed_texts
from estimate_rag.models import Chunk, EmbeddedChunk


def read_chunks(path: Path) -> list[Chunk]:
    """Wczytuje chunki z pliku JSONL (jeden chunk w linii)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Chunk.model_validate_json(line) for line in lines if line.strip()]


def main(argv: list[str] | None = None) -> None:
    """Generuje embeddingi dla wszystkich chunków z pliku wejściowego."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input",
        type=Path,
        default=settings.processed_dir / "chunks.jsonl",
        help="plik JSONL z chunkami (domyślnie data/processed/chunks.jsonl)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.processed_dir / "embedded_chunks.jsonl",
        help="plik wynikowy: chunk i wektor w jednej linii",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="liczba tekstów w jednym zapytaniu do API (domyślnie 64)",
    )
    args = parser.parse_args(argv)

    if not settings.llm_embedding_model:
        parser.error("Brak LLM_EMBEDDING_MODEL w pliku .env.")
    try:
        client = create_client(settings)
    except ValueError as error:
        parser.error(str(error))

    chunks = read_chunks(args.input)
    vectors = embed_texts(
        client,
        settings.llm_embedding_model,
        [chunk.text for chunk in chunks],
        batch_size=args.batch_size,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for chunk, vector in zip(chunks, vectors, strict=True):
            embedded = EmbeddedChunk(**chunk.model_dump(), vector=vector)
            file.write(embedded.model_dump_json() + "\n")
    dimension = len(vectors[0]) if vectors else 0
    print(f"Zapisano {len(vectors)} wektorów (wymiar {dimension}) do {args.output}")


if __name__ == "__main__":
    main()
