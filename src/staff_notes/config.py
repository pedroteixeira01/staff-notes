from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import PositiveInt, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

CONFIG_DIR = Path.home() / ".config" / "staff-notes"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(  # pyright: ignore[reportUnannotatedClassAttribute]
        env_file=CONFIG_DIR / ".env",
        env_ignore_empty=True,
        extra="ignore",
    )

    frequency: PositiveInt = 16000
    block_size: PositiveInt = 1024
    mic_device: int | str | None = None

    record_output_path: str = "."

    local_ai_device: Literal["cuda", "cpu"] = "cuda"
    local_model_size: Literal["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"] = (
        "large-v3-turbo"
    )
    local_model_compute_type: Literal[
        "default", "auto", "float32", "int8_float32", "int8", "int8_float16", "float16"
    ] = "int8_float16"

    transcript_output_path: str | None = None

    summarize_output_path: str | None = None

    local_ai_model: str | None = None
    llm_ai_model: str = "Qwen3-4B-Instruct-2507-Q5_K_M"
    llm_url: str = "http://localhost:8080"

    @field_validator("mic_device", mode="before")
    @classmethod
    def parse_mic_device(cls, value: object) -> object:
        """Turn a numeric string into a device index.

        Environment values are always text, and ``sounddevice`` treats a string as a device
        *name*, so ``"3"`` would never select device 3.

        Args:
            value (object): Raw value received from the environment or the constructor.

        Returns:
            object: ``int`` if ``value`` is a numeric string, otherwise ``value`` unchanged.
        """
        if isinstance(value, str) and value.isdecimal():
            return int(value)
        return value

    @staticmethod
    @lru_cache
    def get_settings() -> Settings:
        return Settings()
