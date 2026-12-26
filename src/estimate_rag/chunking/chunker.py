"""Dzielenie sparsowanych wycen na chunki gotowe do indeksowania.

Z jednej wyceny powstają trzy rodzaje chunków:

* overview - opis procesu z arkusza One-pager,
* step - jeden krok tabeli wyceny z godzinami i komentarzem,
* summary - suma godzin i podział na fazy.

Każdy chunk zna swoje źródło (plik, arkusz, wiersz), żeby odpowiedź asystenta
mogła je zacytować.
"""

import argparse
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from estimate_rag.config import get_settings
from estimate_rag.ingestion.excel_parser import ONE_PAGER_FIELDS
from estimate_rag.languages import Language
from estimate_rag.models import Chunk, ChunkType, Estimate, EstimateStep


@dataclass(frozen=True)
class TextLabels:
    """Etykiety użyte w tekście chunków (w języku wyceny)."""

    process: str
    phase: str
    step: str
    hours: str
    base: str
    extra: str
    comment: str
    summary: str
    total: str
    steps_count: str
    by_phase: str
    longest: str


LABELS: dict[Language, TextLabels] = {
    Language.PL: TextLabels(
        process="Wycena procesu",
        phase="Faza",
        step="Krok",
        hours="Godziny",
        base="bazowe",
        extra="dodatkowe",
        comment="Komentarz",
        summary="Podsumowanie wyceny",
        total="Łącznie godzin",
        steps_count="Liczba kroków",
        by_phase="Godziny wg faz",
        longest="Najdłuższe kroki",
    ),
    Language.ENG: TextLabels(
        process="Estimate of process",
        phase="Phase",
        step="Step",
        hours="Hours",
        base="base",
        extra="extra",
        comment="Comment",
        summary="Estimate summary",
        total="Total hours",
        steps_count="Number of steps",
        by_phase="Hours by phase",
        longest="Longest steps",
    ),
}


LONGEST_STEPS = 3
MAX_LISTED_STEPS = 3
TEMPLATE_SOURCE = "szablon-wyceny"
COLUMNS_NOTE = (
    "Układ arkusza wyceny: w wierszu każdego kroku kolumna D zawiera godziny "
    "bazowe, kolumna E godziny dodatkowe, a kolumna F sumę godzin kroku, czyli D "
    "plus E (przy krokach komponentów w fazie Development dodatkowo z buforem 15%, "
    "zaokrąglonym w górę). Kolumna G to komentarz autora wyceny, a kolumna I "
    "wytyczne szablonu (jak liczyć godziny)."
)


def make_chunk_id(source_file: str, chunk_type: ChunkType, key: str) -> str:
    """Tworzy deterministyczny UUID chunka (to samo wejście daje ten sam wynik)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_file}|{chunk_type}|{key}"))


def build_overview_chunk(estimate: Estimate) -> Chunk:
    """Buduje chunk z opisem procesu na podstawie arkusza One-pager."""
    labels = LABELS[estimate.language]
    one_pager = estimate.one_pager
    lines = [f"{labels.process}: {one_pager.process_name}"]
    for field, spec in ONE_PAGER_FIELDS.items():
        value = getattr(one_pager, field)
        if field != "process_name" and value:
            lines.append(f"{spec.label(estimate.language)}: {value}")
    return Chunk(
        chunk_id=make_chunk_id(estimate.source_file, ChunkType.OVERVIEW, "overview"),
        chunk_type=ChunkType.OVERVIEW,
        text="\n".join(lines),
        source_file=estimate.source_file,
        sheet=estimate.one_pager_sheet,
        row=None,
        client=one_pager.client,
        process_name=one_pager.process_name,
        language=estimate.language,
    )


def build_step_chunk(estimate: Estimate, step: EstimateStep) -> Chunk:
    """Buduje chunk z jednym krokiem wyceny (nazwa, faza, godziny, komentarz)."""
    labels = LABELS[estimate.language]
    one_pager = estimate.one_pager
    text = (
        f"{labels.process}: {one_pager.process_name} ({one_pager.client})\n"
        f"{labels.phase}: {step.phase}\n"
        f"{labels.step} {step.number}: {step.name}\n"
        f"{labels.hours}: {step.total_hours:g} "
        f"({labels.base} {step.base_hours:g}, {labels.extra} {step.extra_hours:g})"
    )
    if step.comment:
        text += f"\n{labels.comment}: {step.comment}"
    return Chunk(
        chunk_id=make_chunk_id(estimate.source_file, ChunkType.STEP, str(step.row)),
        chunk_type=ChunkType.STEP,
        text=text,
        source_file=estimate.source_file,
        sheet=estimate.estimate_sheet,
        row=step.row,
        client=one_pager.client,
        process_name=one_pager.process_name,
        language=estimate.language,
        hours=step.total_hours,
    )


def build_summary_chunk(estimate: Estimate) -> Chunk:
    """Buduje chunk z sumą godzin i podziałem na fazy."""
    labels = LABELS[estimate.language]
    one_pager = estimate.one_pager
    hours_by_phase: dict[str, float] = {}
    for step in estimate.steps:
        hours_by_phase[step.phase] = (
            hours_by_phase.get(step.phase, 0) + step.total_hours
        )
    phases = "; ".join(f"{phase}: {hours:g}" for phase, hours in hours_by_phase.items())
    longest = sorted(estimate.steps, key=lambda step: -step.total_hours)[:LONGEST_STEPS]
    longest_text = "; ".join(
        f"{labels.step} {step.number} {step.name} ({step.total_hours:g})"
        for step in longest
    )
    text = (
        f"{labels.summary}: {one_pager.process_name} ({one_pager.client})\n"
        f"{labels.total}: {estimate.total_hours:g}\n"
        f"{labels.steps_count}: {len(estimate.steps)}\n"
        f"{labels.by_phase}: {phases}\n"
        f"{labels.longest}: {longest_text}"
    )
    return Chunk(
        chunk_id=make_chunk_id(estimate.source_file, ChunkType.SUMMARY, "summary"),
        chunk_type=ChunkType.SUMMARY,
        text=text,
        source_file=estimate.source_file,
        sheet=estimate.estimate_sheet,
        row=None,
        client=one_pager.client,
        process_name=one_pager.process_name,
        language=estimate.language,
        hours=estimate.total_hours,
    )


def build_guideline_chunks(estimates: Sequence[Estimate]) -> list[Chunk]:
    """Buduje chunki z wytycznych szablonu (kolumna I): jeden na unikalną treść.

    Te same wytyczne powtarzają się w każdej wycenie, więc trafiają do bazy raz.
    """
    found: dict[str, tuple[set[str], set[str]]] = {}
    for estimate in estimates:
        for step in estimate.steps:
            text = step.guideline.strip()
            if text:
                names, phases = found.setdefault(text, (set(), set()))
                names.add(step.name)
                phases.add(step.phase)
    texts = {"columns": COLUMNS_NOTE}
    for guideline, (names, phases) in found.items():
        target = (
            f"kroku: {' / '.join(sorted(names))}"
            if len(names) <= MAX_LISTED_STEPS
            else "wielu kroków tej samej fazy"
        )
        texts[guideline] = (
            f"Wytyczna szablonu wyceny dla {target} (faza: "
            f"{' / '.join(sorted(phases))}).\n"
            f"Treść wytycznej (oryginał): {guideline}"
        )
    return [
        Chunk(
            chunk_id=make_chunk_id(TEMPLATE_SOURCE, ChunkType.GUIDELINE, key),
            chunk_type=ChunkType.GUIDELINE,
            text=text,
            source_file=TEMPLATE_SOURCE,
            sheet="Wycena",
            row=None,
            client="",
            process_name="",
            language=Language.PL,
        )
        for key, text in texts.items()
    ]


def chunk_estimate(estimate: Estimate) -> list[Chunk]:
    """Dzieli jedną wycenę na chunki: opis, kroki i podsumowanie."""
    return [
        build_overview_chunk(estimate),
        *(build_step_chunk(estimate, step) for step in estimate.steps),
        build_summary_chunk(estimate),
    ]


def main(argv: list[str] | None = None) -> None:
    """Dzieli sparsowane wyceny (JSON) na chunki i zapisuje je do pliku JSONL."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.processed_dir,
        help="katalog z plikami JSON z parse-estimates (domyślnie data/processed)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.processed_dir / "chunks.jsonl",
        help="plik wynikowy JSONL, jeden chunk w linii",
    )
    args = parser.parse_args(argv)

    chunks: list[Chunk] = []
    estimates: list[Estimate] = []
    for path in sorted(args.input_dir.glob("*.json")):
        estimate = Estimate.model_validate_json(path.read_text(encoding="utf-8"))
        estimates.append(estimate)
        chunks.extend(chunk_estimate(estimate))
    chunks.extend(build_guideline_chunks(estimates))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(chunk.model_dump_json() + "\n")
    print(f"Zapisano {len(chunks)} chunków do {args.output}")


if __name__ == "__main__":
    main()
