"""Wybór wersji językowej arkusza z wycenami, w której są poprawne dane.

Każdy skoroszyt zawiera parę arkuszy na język ('One-pager PL/ENG' oraz
'Wycena PL/ENG'). Zwykle wypełniony jest jeden język, a drugi to pusty szablon.
Reguły wyboru, w kolejności:

1. Brak standardowych arkuszy -> fallback: bierzemy wszystkie arkusze poza ignorowanymi.
2. Standardowe arkusze ma tylko jeden język -> bierzemy ten język.
3. Oba języki -> bierzemy ten, który pokrywa więcej typów arkuszy.
4. Nadal remis -> bierzemy ten, który ma więcej znaków w swoich arkuszach.
5. Nadal remis -> wybieramy polski (żeby wynik był deterministyczny).
"""

import argparse

from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.worksheet.worksheet import Worksheet

from estimate_rag.config import get_settings
from estimate_rag.languages import Language

SHEET_TYPES: dict[str, dict[Language, str]] = {
    "one_pager": {Language.PL: "One-pager PL", Language.ENG: "One-pager ENG"},
    "estimate": {Language.PL: "Wycena PL", Language.ENG: "Wycena ENG"},
}
IGNORED_SHEETS = frozenset({"jira_admin"})

# Characters in an empty template per language and sheet type. Measured on blank
# copies of the workbook. Must be re-measured when the template changes.
TEMPLATE_BASELINE: dict[Language, dict[str, int]] = {
    Language.PL: {"one_pager": 385, "estimate": 2805},
    Language.ENG: {"one_pager": 386, "estimate": 2778},
}

AvailableSheets = dict[Language, dict[str, str]]


@dataclass(frozen=True)
class SheetSelection:
    """Wynik wyboru wersji językowej dla jednego arkusza."""

    language: Language | None
    sheet_names: tuple[str, ...]
    scores: dict[Language, int]
    reason: str


def normalize_sheet_name(name: str) -> str:
    """Zwraca nazwę arkusza bez wielkości liter i spacji (do porównań)."""
    return name.strip().casefold()


def count_sheet_characters(worksheet: Worksheet) -> int:
    """Liczy znaki ze wszystkich niepustych komórek arkusza (bez spacji)."""
    return sum(
        len(text)
        for row in worksheet.iter_rows(values_only=True)
        for value in row
        if value is not None and (text := str(value).strip())
    )


def count_filled_characters(worksheet: Worksheet, baseline: int) -> int:
    """Liczy znaki wpisane ponad szablon (znaki arkusza minus znaki pustego szablonu)."""
    return max(0, count_sheet_characters(worksheet) - baseline)


def find_available_sheets(sheet_titles: list[str]) -> AvailableSheets:
    """Przypisuje każdemu językowi standardowe arkusze, które naprawdę istnieją."""
    by_normalized = {normalize_sheet_name(title): title for title in sheet_titles}
    available: AvailableSheets = {language: {} for language in Language}
    for sheet_type, names in SHEET_TYPES.items():
        for language, expected in names.items():
            actual = by_normalized.get(normalize_sheet_name(expected))
            if actual and normalize_sheet_name(actual) not in IGNORED_SHEETS:
                available[language][sheet_type] = actual
    return available


def choose_language(
    available: AvailableSheets, scores: dict[Language, int]
) -> tuple[Language, str]:
    """Wybiera jeden język, gdy przynajmniej jeden ma standardowe arkusze."""
    present = [language for language in Language if available[language]]
    if len(present) == 1:
        return present[0], f"Standardowe arkusze ma tylko wersja {present[0]}."

    types_anywhere = {t for sheets in available.values() for t in sheets}
    coverage = {
        language: len(types_anywhere & set(available[language]))
        for language in Language
    }
    best = max(coverage.values())
    leaders = [language for language in Language if coverage[language] == best]
    if len(leaders) == 1:
        return leaders[0], (
            f"{leaders[0]} pokrywa więcej typów arkuszy: "
            f"PL={coverage[Language.PL]}, ENG={coverage[Language.ENG]}."
        )

    best_score = max(scores[language] for language in leaders)
    top = [language for language in leaders if scores[language] == best_score]
    if len(top) == 1:
        return top[0], (
            f"Równe pokrycie, ale wersja {top[0]} ma więcej znaków: "
            f"PL={scores[Language.PL]}, ENG={scores[Language.ENG]}."
        )
    return top[
        0
    ], f"Pokrycie i liczba znaków są równe, więc wybrano domyślnie {top[0]}."


def select_language_sheets(file_path: str | Path) -> SheetSelection:
    """Decyduje, które arkusze pliku ``file_path`` mają być analizowane."""
    workbook = load_workbook(Path(file_path), read_only=True, data_only=True)
    try:
        titles = [ws.title for ws in workbook.worksheets]
        available = find_available_sheets(titles)
        scores = {
            language: sum(
                count_filled_characters(
                    workbook[title], TEMPLATE_BASELINE[language][sheet_type]
                )
                for sheet_type, title in sheets.items()
            )
            for language, sheets in available.items()
        }

        if not any(available.values()):
            fallback = tuple(
                t for t in titles if normalize_sheet_name(t) not in IGNORED_SHEETS
            )
            if not fallback:
                raise ValueError(f"Brak arkuszy do analizy pliku {file_path}")
            return SheetSelection(
                None,
                fallback,
                scores,
                "Brak standardowych arkuszy, więc użyto wszystkich poza ignorowanymi.",
            )

        language, reason = choose_language(available, scores)
        ordered = tuple(
            available[language][t] for t in SHEET_TYPES if t in available[language]
        )
        return SheetSelection(language, ordered, scores, reason)
    finally:
        workbook.close()


def main(argv: list[str] | None = None) -> None:
    """Wypisuje decyzję o języku dla każdego arkusza w katalogu."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    input_dir = args.input_dir or get_settings().raw_dir

    paths = sorted(
        p for p in input_dir.glob("*.xls[xm]") if not p.name.startswith("~$")
    )
    for path in paths:
        selection = select_language_sheets(path)
        scores = ", ".join(f"{k}={v}" for k, v in selection.scores.items())
        print(
            f"{path.name}\n  -> {selection.language or 'fallback'} "
            f"[znaki: {scores}] arkusze: {', '.join(selection.sheet_names)}\n"
            f"     {selection.reason}"
        )


if __name__ == "__main__":
    main()
