"""Pamięć rozmowy: przepisywanie pytań uzupełniających na pytania samodzielne."""

from collections.abc import Sequence
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field

MAX_TURNS = 6  # how many of the latest messages are used to understand a follow-up
MAX_TURN_CHARS = 600  # longer messages are cut, the start is enough for context

REWRITE_PROMPT = """\
Dostajesz fragment rozmowy o wycenach projektów i nowe pytanie użytkownika. \
Przepisz nowe pytanie tak, żeby było zrozumiałe bez rozmowy: uzupełnij tylko to, \
co jest konieczne, czyli pominięte nazwy procesów, klientów i systemów. Nie \
dodawaj szczegółów z poprzednich odpowiedzi (faz, kroków, liczb), jeśli nowe \
pytanie o nie nie pyta. Gdy nowe pytanie zmienia wskazany wcześniej element \
(np. inną wycenę, inny rynek, inną fazę), zastąp stary element nowym, a nie łącz \
ich. Gdy pytanie jest już samodzielne, zwróć je bez zmian. Zwróć wyłącznie \
przepisane pytanie po polsku, bez komentarza i bez cudzysłowów.
"""


class Turn(BaseModel):
    """Jedna wypowiedź w rozmowie: pytanie użytkownika albo odpowiedź asystenta."""

    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


def format_history(history: Sequence[Turn]) -> str:
    """Składa ostatnie wypowiedzi w tekst rozmowy, skracając zbyt długie."""
    names = {"user": "Użytkownik", "assistant": "Asystent"}
    lines = []
    for turn in history[-MAX_TURNS:]:
        text = " ".join(turn.text.split())[:MAX_TURN_CHARS]
        lines.append(f"{names[turn.role]}: {text}")
    return "\n".join(lines)


def rewrite_question(
    question: str, history: Sequence[Turn], *, llm: OpenAI, model: str
) -> str:
    """Zamienia pytanie uzupełniające na samodzielne (bez historii: bez zmian)."""
    if not history:
        return question
    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {
            "role": "user",
            "content": (
                f"ROZMOWA:\n{format_history(history)}\n\nNOWE PYTANIE: {question}"
            ),
        },
    ]
    response = llm.chat.completions.create(model=model, messages=messages)
    return (response.choices[0].message.content or "").strip() or question
