"""Modele danych: sparsowana wycena wraz z lokalizacją źródła w pliku Excel."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from estimate_rag.languages import Language


class EstimateStep(BaseModel):
    """Jeden wiersz tabeli wyceny: krok prac wraz z godzinami i komentarzami."""

    model_config = ConfigDict(frozen=True)

    number: str
    name: str
    phase: str
    base_hours: float  # column D
    extra_hours: float  # column E
    total_hours: float  # column F
    comment: str = ""  # column G (author's comment)
    guideline: str = ""  # column I (template tutorial note)
    row: int  # Excel row number, used to cite the source


class OnePager(BaseModel):
    """Pola arkusza One-pager: ogólne informacje o projekcie."""

    model_config = ConfigDict(frozen=True)

    client: str = ""
    department: str = ""
    process_name: str = ""
    description: str = ""
    sme: str = ""
    vpn: str = ""
    vm: str = ""
    other_infra: str = ""
    accesses: str = ""
    item_time: str = ""
    monthly_items: str = ""


class Estimate(BaseModel):
    """Jedna sparsowana wycena: dane z jednego pliku Excel."""

    model_config = ConfigDict(frozen=True)

    source_file: str
    language: Language
    one_pager_sheet: str
    estimate_sheet: str
    one_pager: OnePager
    steps: list[EstimateStep]
    total_hours: float


class ChunkType(StrEnum):
    """Rodzaj fragmentu wyceny przygotowanego do indeksowania."""

    OVERVIEW = "overview"
    STEP = "step"
    SUMMARY = "summary"
    GUIDELINE = "guideline"


class Chunk(BaseModel):
    """Fragment tekstu z metadanymi źródła, gotowy do zamiany na wektor."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    chunk_type: ChunkType
    text: str
    source_file: str
    sheet: str
    row: int | None
    client: str
    process_name: str
    language: Language
    hours: float | None = None


class EmbeddedChunk(Chunk):
    """Chunk razem z wektorem jego tekstu."""

    vector: list[float]
