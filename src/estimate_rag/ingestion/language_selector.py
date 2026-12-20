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

from openpyxl.worksheet.worksheet import Worksheet

from estimate_rag.languages import Language

SHEET_TYPES: dict[str, dict[Language, str]] = {
    "one_pager": {Language.PL: "One-pager PL", Language.ENG: "One-pager ENG"},
    "estimate": {Language.PL: "Wycena PL", Language.ENG: "Wycena ENG"},
}
IGNORED_SHEETS = frozenset({"jira_admin"})

AvailableSheets = dict[Language, dict[str, str]]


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
