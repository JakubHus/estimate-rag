"""Wyszukuje wyceny najbardziej podobne do opisu: jedno trafienie na projekt."""

import argparse
import textwrap

from qdrant_client.models import PointGroup

from estimate_rag.config import get_settings
from estimate_rag.embeddings.client import create_client, embed_texts
from estimate_rag.languages import Language
from estimate_rag.models import ChunkType
from estimate_rag.vectorstore.store import (
    create_qdrant_client,
    get_total_hours,
    search_chunk_groups,
)


def format_group(rank: int, group: PointGroup, total_hours: float | None) -> str:
    """Opisuje jedną wycenę: najlepsze podobieństwo, sumę godzin i fragmenty."""
    best = group.hits[0]
    payload = best.payload or {}
    hours = f"{total_hours:g}" if total_hours is not None else "brak danych"
    lines = [
        f"{rank}. [{best.score:.3f}] {payload['client']} — {payload['process_name']}",
        f"   plik: {payload['source_file']} | suma godzin: {hours}",
    ]
    for hit in group.hits:
        hit_payload = hit.payload or {}
        place = f"arkusz {hit_payload['sheet']}"
        if hit_payload.get("row") is not None:
            place += f", wiersz {hit_payload['row']}"
        # the first line only repeats the process header, so skip it in the preview
        body = hit_payload["text"].split("\n", 1)[-1]
        preview = textwrap.shorten(" ".join(body.split()), width=160, placeholder="…")
        lines.append(f"   - {place}: {preview}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Zamienia opis na wektor i wypisuje najbardziej podobne wyceny."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query", help="opis szukanego procesu lub projektu")
    parser.add_argument("--limit", type=int, default=5, help="liczba wycen (5)")
    parser.add_argument(
        "--per-project",
        type=int,
        default=2,
        help="ile fragmentów pokazać przy każdej wycenie (2)",
    )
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
        collection = settings.qdrant_collection
        groups = search_chunk_groups(
            store,
            collection,
            vector,
            limit=args.limit,
            per_group=args.per_project,
            filters=filters,
        )
        totals = get_total_hours(store, collection, [str(g.id) for g in groups])
    finally:
        store.close()

    if not groups:
        print("Brak wyników. Sprawdź filtry albo czy uruchomiono index-chunks.")
        return
    print(
        "\n\n".join(
            format_group(rank, group, totals.get(str(group.id)))
            for rank, group in enumerate(groups, 1)
        )
    )


if __name__ == "__main__":
    main()
