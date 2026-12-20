"""Wersje językowe występujące w skoroszycie wyceny."""

from enum import StrEnum


class Language(StrEnum):
    """Wersja językowa pary arkuszy (One-pager i Wycena)."""

    PL = "PL"
    ENG = "ENG"
