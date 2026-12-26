"""Odpowiadanie na pytania o wyceny na podstawie fragmentów z bazy Qdrant."""

import json
import re
from collections.abc import Sequence
from typing import Any

from openai import OpenAI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import PointGroup, ScoredPoint

from estimate_rag.config import Settings
from estimate_rag.embeddings.client import embed_texts
from estimate_rag.rag.conversation import Turn, rewrite_question
from estimate_rag.rag.translation import translate_question
from estimate_rag.vectorstore.store import (
    get_chunk_texts,
    get_total_hours,
    list_summaries,
    merge_groups,
    merge_points,
    search_chunk_groups,
    search_guidelines,
)

SYSTEM_PROMPT = """\
Jesteś asystentem, który pomaga pracownikom przygotowywać wyceny projektów \
automatyzacji. Odpowiadasz wyłącznie na podstawie fragmentów wycen z sekcji \
KONTEKST. Zasady:
- Jeśli kontekst nie wystarcza do odpowiedzi, napisz o tym wprost i nie zgaduj.
- W tekście powołuj się na źródła w nawiasach kwadratowych, np. [1] albo [2].
- Podając liczby godzin, wskazuj, z której wyceny pochodzą. Nie wymyślaj liczb.
- Przy pytaniach o czas pracy całego procesu lub projektu, w których nie wskazano \
konkretnej wyceny, wypisz w osobnych liniach podobne wyceny tego samego rodzaju \
procesu (klient, proces, suma godzin, źródło), pomiń wyceny innych procesów, a na \
końcu podaj przedział od najmniejszej do największej sumy. Zaznacz, że to \
orientacyjne porównanie, a nie wycena.
- Gdy pytanie dotyczy jednej wskazanej wyceny, jednej fazy albo jednego kroku, \
odpowiedz tylko dla tej wyceny i nie dodawaj innych wycen ani porównań (pytania o \
porównanie lub ranking wycen to inny przypadek).
- Na pytanie o liczbę wycen w bazie odpowiedz samą liczbą z sekcji WSZYSTKIE WYCENY \
WG SUMY GODZIN, bez numerów [n] i bez wypisywania wycen.

- Na pytanie o to, ile godzin zajmie dany proces, podaj najpierw sumę godzin \
najbardziej podobnej wyceny, czyli całego procesu. Godziny faz lub pojedynczych \
kroków podawaj tylko wtedy, gdy o nie zapytano.

- Odpowiadaj po polsku, zwięźle i konkretnie.

Każda wycena w KONTEKŚCIE ma: OPIS (klient, SME, dostępy, wolumen, opis procesu), \
PODSUMOWANIE (suma godzin, liczba kroków, godziny wg faz, najdłuższe kroki) oraz \
wybrane KROKI pasujące do pytania. Liczby kroków i godzin faz bierz z PODSUMOWANIA, \
a nie z samych wybranych kroków.

Wycena z sekcji POZOSTAŁE WYCENY W BAZIE ma tylko PODSUMOWANIE. Korzystaj z niej do \
porównań (np. która jest najdroższa) i gdy pytanie dotyczy właśnie tej wyceny. Numery \
[n] w tekście i w polu "wyceny" dotyczą wszystkich wycen z KONTEKSTU.
Pytania o najdroższą, najtańszą lub liczbę wycen rozstrzygaj na podstawie sekcji \
WSZYSTKIE WYCENY WG SUMY GODZIN.

Sekcja WYTYCZNE SZABLONU WYCEN zawiera zasady wypełniania szablonu (np. ile procent \
czego liczyć w kolumnie D, kiedy dodać godziny w kolumnie E). Są po angielsku, a Ty \
odpowiadasz po polsku. To nie są wyceny: nie nadawaj im numerów [n] i nie wpisuj ich \
do pola "wyceny".

Odpowiedz wyłącznie obiektem JSON (bez znaczników ``` i bez dodatkowego tekstu) \
o czterech polach, w tej kolejności:
"pasuje": true, gdy odpowiadasz na podstawie KONTEKSTU: pytanie dotyczy wyceny \
wskazanej z nazwy (np. jej SME, dostępów, liczby kroków, godzin faz), rodzaju \
procesu, który jest w KONTEKŚCIE, całej bazy (porównanie, ranking, liczba wycen) \
albo zasad szablonu z sekcji WYTYCZNE SZABLONU WYCEN; false tylko wtedy, gdy w \
KONTEKŚCIE są wyłącznie wyceny innych procesów niż ten, o który pytano (to, że \
używają tego samego systemu, np. SAP, nie wystarcza), i odmawiasz odpowiedzi,
"odpowiedz": tekst odpowiedzi (możesz używać **pogrubień** i list z myślnikami),
"wyceny": lista numerów wycen z KONTEKSTU, o których mówi odpowiedź (przy pytaniu \
tylko o liczbę wycen wpisz []); gdy "pasuje" jest false, wpisz [],
"godziny": true tylko wtedy, gdy pytanie dotyczy czasu lub kosztu całego procesu \
albo projektu (suma godzin całej wyceny) albo porównania sum godzin wycen; false \
we wszystkich pozostałych przypadkach, także gdy pytanie dotyczy godzin jednej \
fazy lub jednego kroku (mimo słowa "godzin"), SME, dostępów, liczby kroków, zasad \
szablonu, liczby wycen albo wyliczenia wycen na dany temat. Przykłady: "Ile godzin \
zajmie robot do księgowania faktur?" to true; "Ile godzin trwa faza Hypercare w \
wycenie skanera?" to false; "Które wyceny dotyczą skanowania cen?" to false.
"""

NO_MATCH_TEXT = (
    "Nie znalazłem w bazie wycen wystarczająco podobnych do tego pytania. "
    "Opisz proces, system lub klienta, o który pytasz."
)


class Source(BaseModel):
    """Wycena, z której pochodzą fragmenty użyte w odpowiedzi."""

    index: int
    client: str
    process_name: str
    source_file: str
    total_hours: float | None
    score: float
    locations: list[str]


class Answer(BaseModel):
    """Odpowiedź modelu wraz ze źródłami, na których się opiera."""

    text: str
    sources: list[Source]
    related: list[Source]
    standalone_question: str = ""
    show_hours: bool = True


def strip_header(text: str) -> str:
    """Usuwa pierwszą linię chunka (nagłówek procesu powtarzany w każdym chunku)."""
    return " ".join(text.split("\n", 1)[-1].split())


def cited_numbers(text: str) -> set[int]:
    """Zwraca numery źródeł wskazane w tekście w nawiasach kwadratowych."""
    return {int(number) for number in re.findall(r"\[(\d+)\]", text)}


def parse_reply(raw: str) -> tuple[str, set[int], bool]:
    """Wyciąga z odpowiedzi modelu tekst, numery wycen i znacznik czasu pracy.

    Gdy model nie zwrócił poprawnego JSON-a, używa całego tekstu i numerów [n].
    """
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start : end + 1], strict=False)
            text = str(data["odpowiedz"]).strip()
            show_hours = data.get("godziny") is not False
            if data.get("pasuje") is False:
                return text, set(), show_hours
            numbers = {int(number) for number in data.get("wyceny", [])}
            return text, numbers, show_hours
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
    return raw, cited_numbers(raw), True


def select_sources(sources: Sequence[Source], numbers: set[int]) -> list[Source]:
    """Zostawia tylko źródła o wskazanych numerach."""
    return [source for source in sources if source.index in numbers]


def build_sources(
    groups: Sequence[PointGroup], totals: dict[str, float]
) -> list[Source]:
    """Zamienia grupy trafień na ponumerowane źródła."""
    sources: list[Source] = []
    for index, group in enumerate(groups, 1):
        first = group.hits[0].payload or {}
        locations = []
        for hit in group.hits:
            payload = hit.payload or {}
            place = f"arkusz {payload['sheet']}"
            if payload.get("row") is not None:
                place += f", wiersz {payload['row']}"
            locations.append(place)
        sources.append(
            Source(
                index=index,
                client=first["client"],
                process_name=first["process_name"],
                source_file=str(group.id),
                total_hours=totals.get(str(group.id)),
                score=group.hits[0].score,
                locations=locations,
            )
        )
    return sources


def flatten_fields(text: str) -> str:
    """Zamienia chunk z polami w osobnych liniach na jedną linię (bez nagłówka)."""
    return "; ".join(text.split("\n")[1:])


def build_catalog_sources(
    summaries: Sequence[dict[str, Any]], known: set[str], start: int
) -> list[Source]:
    """Numeruje wyceny spoza wyników wyszukiwania, by model mógł się na nie powołać."""
    others = [item for item in summaries if item["source_file"] not in known]
    return [
        Source(
            index=start + offset,
            client=item["client"],
            process_name=item["process_name"],
            source_file=item["source_file"],
            total_hours=item.get("hours"),
            score=0.0,
            locations=[],
        )
        for offset, item in enumerate(others)
    ]


def build_catalog(
    sources: Sequence[Source], summaries: Sequence[dict[str, Any]]
) -> str:
    """Składa sekcję z podsumowaniami wycen, których nie znalazło wyszukiwanie."""
    texts = {item["source_file"]: item["text"] for item in summaries}
    blocks = []
    for source in sources:
        hours = f"{source.total_hours:g}" if source.total_hours is not None else "brak"
        blocks.append(
            f"[{source.index}] {source.client} - {source.process_name} "
            f"(plik: {source.source_file}, suma godzin: {hours})\n"
            f"PODSUMOWANIE: {flatten_fields(texts[source.source_file])}"
        )
    return "\n\n".join(blocks)


def build_ranking(sources: Sequence[Source]) -> str:
    """Zestawia wszystkie wyceny od największej do najmniejszej sumy godzin."""
    ranked = sorted(sources, key=lambda source: -(source.total_hours or 0))
    return "\n".join(
        f"[{source.index}] {source.client} - {source.process_name}: "
        f"{source.total_hours or 0:g} h"
        for source in ranked
    )


def build_context(
    groups: Sequence[PointGroup],
    sources: Sequence[Source],
    details: dict[str, dict[str, str]],
) -> str:
    """Składa kontekst: dla każdej wyceny nagłówek, opis, podsumowanie i kroki."""
    blocks = []
    for group, source in zip(groups, sources, strict=True):
        hours = f"{source.total_hours:g}" if source.total_hours is not None else "brak"
        lines = [
            f"[{source.index}] {source.client} - {source.process_name} "
            f"(plik: {source.source_file}, suma godzin: {hours})"
        ]
        found = details.get(source.source_file, {})
        if "overview" in found:
            lines.append(f"OPIS: {flatten_fields(found['overview'])}")
        if "summary" in found:
            lines.append(f"PODSUMOWANIE: {flatten_fields(found['summary'])}")
        for hit, location in zip(group.hits, source.locations, strict=True):
            payload = hit.payload or {}
            if payload["chunk_type"] == "step":
                lines.append(f"- KROK ({location}) {strip_header(payload['text'])}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(question: str, context: str) -> list[dict[str, str]]:
    """Składa wiadomości dla modelu: instrukcja, kontekst i pytanie użytkownika."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"KONTEKST:\n{context}\n\nPYTANIE: {question}"},
    ]


def build_guidelines(hits: Sequence[ScoredPoint]) -> str:
    """Składa sekcję z wytycznymi szablonu znalezionymi dla pytania."""
    return "\n".join(
        f"- {' '.join((hit.payload or {})['text'].split())}" for hit in hits
    )


def build_estimates_context(
    store: QdrantClient, collection: str, groups: Sequence[PointGroup]
) -> tuple[str, list[Source], list[Source]]:
    """Składa kontekst z wycen; zwraca go z wycenami znalezionymi i wszystkimi."""
    files = [str(group.id) for group in groups]
    sources = build_sources(groups, get_total_hours(store, collection, files))
    details = get_chunk_texts(store, collection, files, ["overview", "summary"])
    context = build_context(groups, sources, details)
    summaries = list_summaries(store, collection)
    others = build_catalog_sources(summaries, set(files), len(sources) + 1)
    if others:
        context += "\n\nPOZOSTAŁE WYCENY W BAZIE (tylko podsumowania):\n"
        context += build_catalog(others, summaries)
    everything = [*sources, *others]
    context += (
        "\n\nWSZYSTKIE WYCENY WG SUMY GODZIN "
        f"(od największej, razem {len(everything)}):\n{build_ranking(everything)}"
    )
    return context, sources, everything


def answer_question(
    question: str,
    *,
    settings: Settings,
    llm: OpenAI,
    store: QdrantClient,
    history: Sequence[Turn] = (),
    limit: int = 4,
    per_project: int = 3,
) -> Answer:
    """Odpowiada na pytanie: szuka podobnych wycen i pyta o odpowiedź model."""
    question = rewrite_question(
        question, history, llm=llm, model=settings.llm_chat_model
    )
    translated = translate_question(question, llm=llm, model=settings.llm_chat_model)
    texts = [question]
    if translated.casefold() != question.casefold():
        texts.append(translated)
    vectors = embed_texts(llm, settings.llm_embedding_model, texts)
    collection = settings.qdrant_collection
    groups = merge_groups(
        [
            search_chunk_groups(
                store, collection, vector, limit=limit, per_group=per_project
            )
            for vector in vectors
        ],
        limit,
    )
    if not groups:
        return Answer(
            text="Nie znalazłem żadnych wycen. Sprawdź, czy uruchomiono index-chunks.",
            sources=[],
            related=[],
            standalone_question=question,
        )
    guidelines = [
        hit
        for hit in merge_points(
            [search_guidelines(store, collection, vector) for vector in vectors], 3
        )
        if hit.score >= settings.min_similarity
    ]
    if groups[0].hits[0].score < settings.min_similarity:
        groups = []
    if not groups and not guidelines:
        return Answer(
            text=NO_MATCH_TEXT, sources=[], related=[], standalone_question=question
        )
    context, sources, everything = "", [], []
    if groups:
        context, sources, everything = build_estimates_context(
            store, collection, groups
        )
    if guidelines:
        context += f"\n\nWYTYCZNE SZABLONU WYCEN:\n{build_guidelines(guidelines)}"
    messages = build_messages(question, context.strip())
    response = llm.chat.completions.create(
        model=settings.llm_chat_model, messages=messages
    )
    raw = (response.choices[0].message.content or "").strip()
    text, numbers, show_hours = parse_reply(raw)
    return Answer(
        text=text,
        sources=select_sources(everything, numbers),
        related=sources,
        standalone_question=question,
        show_hours=show_hours,
    )
