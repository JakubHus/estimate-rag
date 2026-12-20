"""Parser arkuszy z wycenami: pola One-pagera i kroki z arkusza Wycena.

Parser korzysta ze stałego układu arkuszy i zapamiętuje numer wiersza każdego
kroku, żeby odpowiedzi asystenta mogły wskazywać źródło informacji.
Wartości czytamy z cache Excela, czyli wyniki formuł.
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.cell.cell import Cell
from openpyxl.worksheet.worksheet import Worksheet

from estimate_rag.config import get_settings
from estimate_rag.ingestion.language_selector import select_language_sheets
from estimate_rag.languages import Language
from estimate_rag.models import Estimate, EstimateStep, OnePager

FIRST_TABLE_ROW = 7
COL_NUMBER = 2
COL_NAME = 3
COL_BASE = 4
COL_EXTRA = 5
COL_TOTAL = 6
COL_COMMENT = 7
COL_GUIDELINE = 9

COL_VALUE = 3

TOTAL_LABELS = {Language.PL: "godziny:", Language.ENG: "total hours:"}
PHASE_NUMBER = re.compile(r"^[IVX]+\.$")


@dataclass(frozen=True)
class FieldSpec:
    """Opis pola One-pagera: etykieta w każdym języku i położenie wartości."""

    pl: str
    eng: str
    label_column: int = 3
    value_row_offset: int = 1

    def label(self, language: Language) -> str:
        """Zwraca etykietę pola w danym języku."""
        return self.pl if language is Language.PL else self.eng


ONE_PAGER_FIELDS: dict[str, FieldSpec] = {
    "client": FieldSpec("Klient", "Client name"),
    "department": FieldSpec("Departament/Nazwa zespołu", "Department/Team name"),
    "process_name": FieldSpec("Nazwa procesu", "Process name"),
    "description": FieldSpec(
        "Wysokopoziomowy opis procesu", "High Level process description"
    ),
    "sme": FieldSpec("SME & osoby kontaktowe", "SME & contacts"),
    "vpn": FieldSpec("VPN", "VPN"),
    "vm": FieldSpec("VM", "VM"),
    "other_infra": FieldSpec("Inne", "Other"),
    "accesses": FieldSpec(
        "Dostępy", "System Accesses", label_column=2, value_row_offset=0
    ),
    "item_time": FieldSpec(
        "Czas procesowania jednej transakcji", "1 item processing time"
    ),
    "monthly_items": FieldSpec("Ilość transakcji miesięcznie", "Monthly item no."),
}


def normalize_text(value: Any) -> str:
    """Zwraca tekst komórki bez wielkości liter i zbędnych spacji (do porównań)."""
    return "" if value is None else str(value).strip().casefold()


def to_text(value: Any) -> str:
    """Zamienia wartość komórki na tekst, liczby całkowite bez '.0'."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def to_number(cell: Cell) -> float:
    """Zwraca liczbę z komórki. Pusta komórka to 0, tekst to błąd."""
    value = cell.value
    if value is None or value == "":
        return 0.0
    try:
        return float(str(value).replace(",", "."))
    except ValueError:
        raise ValueError(
            f"Komórka {cell.coordinate}: oczekiwano liczby, jest {value!r}"
        ) from None


def read_one_pager(worksheet: Worksheet, language: Language) -> OnePager:
    """Czyta pola arkusza One-pager. Brakujące etykiety dają puste pola."""
    values: dict[str, str] = {}
    for field, spec in ONE_PAGER_FIELDS.items():
        wanted = normalize_text(spec.label(language))
        for row in range(1, worksheet.max_row + 1):
            if normalize_text(worksheet.cell(row, spec.label_column).value) == wanted:
                value_cell = worksheet.cell(row + spec.value_row_offset, COL_VALUE)
                values[field] = to_text(value_cell.value)
                break
    return OnePager(**values)


def read_steps(
    worksheet: Worksheet, language: Language
) -> tuple[list[EstimateStep], float]:
    """Czyta kroki tabeli wyceny i sumę godzin z wiersza podsumowania."""
    total_label = normalize_text(TOTAL_LABELS[language])
    steps: list[EstimateStep] = []
    phase = ""
    for row in range(FIRST_TABLE_ROW, worksheet.max_row + 1):
        number = to_text(worksheet.cell(row, COL_NUMBER).value)
        name = to_text(worksheet.cell(row, COL_NAME).value)
        if normalize_text(name) == total_label:
            return steps, to_number(worksheet.cell(row, COL_TOTAL))
        if PHASE_NUMBER.match(number):
            phase = name
        elif number.isdigit():
            steps.append(
                EstimateStep(
                    number=number,
                    name=name,
                    phase=phase,
                    base_hours=to_number(worksheet.cell(row, COL_BASE)),
                    extra_hours=to_number(worksheet.cell(row, COL_EXTRA)),
                    total_hours=to_number(worksheet.cell(row, COL_TOTAL)),
                    comment=to_text(worksheet.cell(row, COL_COMMENT).value),
                    guideline=to_text(worksheet.cell(row, COL_GUIDELINE).value),
                    row=row,
                )
            )
    raise ValueError(f"Nie znaleziono wiersza z sumą godzin ({TOTAL_LABELS[language]})")


def parse_workbook(file_path: str | Path) -> Estimate:
    """Parsuje jeden skoroszyt wyceny (wersja językowa wybierana automatycznie)."""
    path = Path(file_path)
    selection = select_language_sheets(path)
    if selection.language is None or len(selection.sheet_names) != 2:
        raise ValueError(
            f"{path.name}: brak kompletu standardowych arkuszy (fallback), "
            "parser deterministyczny go nie obsługuje."
        )
    language = selection.language
    one_pager_sheet, estimate_sheet = selection.sheet_names

    workbook = load_workbook(path, data_only=True)
    try:
        one_pager = read_one_pager(workbook[one_pager_sheet], language)
        steps, total_hours = read_steps(workbook[estimate_sheet], language)
    finally:
        workbook.close()

    return Estimate(
        source_file=path.name,
        language=language,
        one_pager_sheet=one_pager_sheet,
        estimate_sheet=estimate_sheet,
        one_pager=one_pager,
        steps=steps,
        total_hours=total_hours,
    )


def main(argv: list[str] | None = None) -> None:
    """Parsuje wszystkie wyceny z katalogu i zapisuje je jako pliki JSON."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.raw_dir,
        help="katalog z plikami Excel (domyślnie data/raw)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.processed_dir,
        help="katalog na pliki JSON (domyślnie data/processed)",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        p for p in args.input_dir.glob("*.xls[xm]") if not p.name.startswith("~$")
    )
    parsed = skipped = 0
    for path in paths:
        try:
            estimate = parse_workbook(path)
        except ValueError as error:
            print(f"POMINIĘTO: {error}")
            skipped += 1
            continue
        target = args.output_dir / f"{path.stem}.json"
        target.write_text(estimate.model_dump_json(indent=2), encoding="utf-8")
        print(
            f"OK: {path.name} -> {target.name} "
            f"(kroków: {len(estimate.steps)}, godzin: {estimate.total_hours:g})"
        )
        parsed += 1
    print(f"Gotowe: sparsowano {parsed}, pominięto {skipped}.")


if __name__ == "__main__":
    main()
