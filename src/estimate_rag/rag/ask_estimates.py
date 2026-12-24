"""Odpowiada na pytania o wyceny, korzystając z bazy Qdrant i modelu językowego."""

import argparse

import openai

from estimate_rag.config import get_settings
from estimate_rag.embeddings.client import create_client
from estimate_rag.rag.answer import Answer, answer_question
from estimate_rag.vectorstore.store import create_qdrant_client


def format_hours(total_hours: float | None) -> str:
    """Zapisuje sumę godzin albo znak zapytania, gdy brak danych."""
    return f"{total_hours:g} h" if total_hours is not None else "?"


def format_answer(answer: Answer) -> str:
    """Składa odpowiedź i listę źródeł do wypisania w terminalu."""
    lines = [answer.text]
    if answer.sources:
        lines.append("\nŹródła:")
        for source in answer.sources:
            lines.append(
                f"[{source.index}] {source.client} — {source.process_name} "
                f"({format_hours(source.total_hours)}) | {source.source_file}"
            )
            lines.extend(f"    {place}" for place in source.locations)
    if answer.related:
        lines.append("\nPodobne wyceny (z bazy, niezależnie od odpowiedzi modelu):")
        for source in answer.related:
            lines.append(
                f"  [{source.score:.3f}] {source.client} — "
                f"{source.process_name}: {format_hours(source.total_hours)}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Zadaje pytanie o wyceny i wypisuje odpowiedź ze źródłami."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", help="pytanie o wyceny")
    parser.add_argument(
        "--limit", type=int, default=4, help="liczba wycen w kontekście"
    )
    parser.add_argument(
        "--per-project", type=int, default=3, help="fragmentów z jednej wyceny (3)"
    )
    args = parser.parse_args(argv)

    if not settings.llm_embedding_model or not settings.llm_chat_model:
        parser.error("Brak LLM_EMBEDDING_MODEL lub LLM_CHAT_MODEL w pliku .env.")
    try:
        llm = create_client(settings)
    except ValueError as error:
        parser.error(str(error))

    store = create_qdrant_client(settings)
    try:
        answer = answer_question(
            args.question,
            settings=settings,
            llm=llm,
            store=store,
            limit=args.limit,
            per_project=args.per_project,
        )
    except openai.OpenAIError as error:
        parser.error(f"Błąd połączenia z modelem: {error}")
    finally:
        store.close()
    print(format_answer(answer))


if __name__ == "__main__":
    main()
