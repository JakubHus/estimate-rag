"""Ustawienia aplikacji wczytane ze zmiennych środowiskowych lub pliku .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Konfiguracja typowana ze zmiennych środowiskowych lub pliku .env."""

    model_config = SettingsConfigDict(
        env_file="./.env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_embedding_model: str = ""
    llm_chat_model: str = ""
    min_similarity: float = 0.4
    qdrant_url: str = ""
    qdrant_collection: str = "estimates"
    data_dir: Path = Path("data")

    @property
    def raw_dir(self) -> Path:
        """Katalog z plikami Excel."""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Katalog z przetworzonymi wycenami i fragmentami tekstu (JSON)."""
        return self.data_dir / "processed"

    @property
    def qdrant_dir(self) -> Path:
        """Katalog lokalnej bazy Qdrant (używany, gdy nie podano QDRANT_URL)."""
        return self.data_dir / "qdrant"


@lru_cache
def get_settings() -> Settings:
    """Zwraca ustawienia z cache, żeby środowisko było czytane tylko raz."""
    return Settings()
