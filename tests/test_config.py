# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from staff_notes.config import Settings
from tests.conftest import load_settings


def test_defaults() -> None:
    settings = load_settings(None)

    assert settings.frequency == 16000
    assert settings.block_size == 1024
    assert settings.mic_device is None
    assert settings.record_output_path == "."
    assert settings.transcript_output_path is None
    assert settings.summarize_output_path is None
    assert settings.local_ai_model is None
    assert settings.llm_ai_model == "Qwen3-4B-Instruct-2507-Q5_K_M"


def test_environment_variables_override_the_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FREQUENCY", "8000")
    monkeypatch.setenv("BLOCK_SIZE", "256")
    monkeypatch.setenv("RECORD_OUTPUT_PATH", str(tmp_path / "recordings"))

    settings = load_settings(None)

    assert settings.frequency == 8000
    assert settings.block_size == 256
    assert settings.record_output_path == str(tmp_path / "recordings")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("FREQUENCY", "0"),
        ("FREQUENCY", "-1"),
        ("FREQUENCY", "abc"),
        ("BLOCK_SIZE", "0"),
        ("BLOCK_SIZE", "-5"),
        ("BLOCK_SIZE", "1.5"),
    ],
)
def test_invalid_numbers_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=name.lower()):
        load_settings(None)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("3", 3), ("0", 0), ("USB Mic", "USB Mic"), ("hw:1,0", "hw:1,0")],
)
def test_mic_device_numbers_become_indexes_and_names_stay_text(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: int | str
) -> None:
    monkeypatch.setenv("MIC_DEVICE", raw)

    device = load_settings(None).mic_device

    assert device == expected
    assert type(device) is type(expected)


def test_mic_device_accepts_an_int_given_directly(make_settings: Callable[..., Settings]) -> None:
    assert make_settings(mic_device=4).mic_device == 4


@pytest.mark.parametrize(
    ("name", "attribute", "default"),
    [
        ("FREQUENCY", "frequency", 16000),
        ("BLOCK_SIZE", "block_size", 1024),
        ("MIC_DEVICE", "mic_device", None),
    ],
)
def test_empty_environment_variables_count_as_unset(
    monkeypatch: pytest.MonkeyPatch, name: str, attribute: str, default: int | None
) -> None:
    monkeypatch.setenv(name, "")

    assert getattr(load_settings(None), attribute) == default


def test_values_are_read_from_the_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FREQUENCY=8000\nMIC_DEVICE=2\nLLM_AI_MODEL=some-model\n")

    settings = load_settings(env_file)

    assert settings.frequency == 8000
    assert settings.mic_device == 2
    assert settings.llm_ai_model == "some-model"


def test_empty_values_in_the_env_file_count_as_unset(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("BLOCK_SIZE=\n")

    assert load_settings(env_file).block_size == 1024


def test_environment_variables_win_over_the_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FREQUENCY=8000\n")
    monkeypatch.setenv("FREQUENCY", "22050")

    assert load_settings(env_file).frequency == 22050


def test_unknown_keys_in_the_env_file_are_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SOMETHING_ELSE=1\nFREQUENCY=8000\n")

    assert load_settings(env_file).frequency == 8000


def test_get_settings_is_cached() -> None:
    first = Settings.get_settings()

    assert Settings.get_settings() is first

    Settings.get_settings.cache_clear()
    assert Settings.get_settings() is not first
