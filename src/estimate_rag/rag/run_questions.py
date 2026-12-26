"""Zadaje serię pytań z pliku i zapisuje odpowiedzi do jednego pliku Markdown."""

import argparse
from pathlib import Path

import openai

from estimate_rag.config import get_settings
from estimate_rag.embeddings.client import create_client
from estimate_rag.rag.answer import Answer, answer_question
from estimate_rag.rag.ask_estimates import format_hours
from estimate_rag.vectorstore.store import create_qdrant_client


def read_questions(path: Path) -> list[str]:
    """Czyta pytania z pliku: jedno w linii, puste linie i linie z # są pomijane."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def format_entry(number: int, question: str, answer: Answer) -> str:
    """Składa wpis do raportu: pytanie, odpowiedź, źródła i przedział godzin."""
    lines = [f"## {number}. {question}", "", answer.text, ""]
    if answer.sources:
        hours = [s.total_hours for s in answer.sources if s.total_hours is not None]
        if hours and answer.show_hours:
            lines.append(f"**Przedział:** {min(hours):g}-{max(hours):g} h")
        lines.append("**Źródła:**")
        for source in answer.sources:
            label = f"[{source.index}] {source.client} - {source.process_name}"
            lines.append(f"- {label} ({format_hours(source.total_hours)})")
    else:
        lines.append("**Źródła:** brak")
    related = ", ".join(f"{s.client} ({s.score:.2f})" for s in answer.related)
    lines.append(f"**Podobne wyceny:** {related or 'brak'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Zadaje wszystkie pytania z pliku i zapisuje odpowiedzi do raportu."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--questions",
        type=Path,
        default=settings.data_dir / "questions.txt",
        help="plik z pytaniami, jedno w linii (domyślnie data/questions.txt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.data_dir / "answers.md",
        help="plik wynikowy Markdown (domyślnie data/answers.md)",
    )
    args = parser.parse_args(argv)

    if not args.questions.exists():
        parser.error(f"Brak pliku z pytaniami: {args.questions}")
    if not settings.llm_embedding_model or not settings.llm_chat_model:
        parser.error("Brak LLM_EMBEDDING_MODEL lub LLM_CHAT_MODEL w pliku .env.")
    questions = read_questions(args.questions)
    llm = create_client(settings)
    store = create_qdrant_client(settings)
    entries: list[str] = []
    try:
        for number, question in enumerate(questions, 1):
            print(f"Pytanie {number}/{len(questions)}: {question}")
            try:
                answer = answer_question(
                    question, settings=settings, llm=llm, store=store
                )
                entries.append(format_entry(number, question, answer))
            except openai.OpenAIError as error:
                entries.append(f"## {number}. {question}\n\nBŁĄD: {error}")
    finally:
        store.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    print(f"Zapisano {len(entries)} odpowiedzi do {args.output}")


if __name__ == "__main__":
    main()
