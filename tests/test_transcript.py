# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false
# pyright: reportUnusedParameter=false
import ctypes
import importlib.util
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import final

import pytest

from staff_notes.config import Settings
from staff_notes.transcription.transcript import Transcriber, Utterance, format_transcript
from tests.conftest import FIXTURES_DIR

WAV = FIXTURES_DIR / "tone_mono_2s.wav"


@dataclass(frozen=True)
class FakeSegment:
    start: float
    end: float
    text: str


@final
class FakeModel:
    def __init__(self, by_file: dict[str, list[tuple[float, float, str]]]) -> None:
        self.by_file = by_file
        self.calls: list[dict[str, object]] = []

    def transcribe(self, audio: str, **kwargs: object) -> tuple[list[FakeSegment], None]:
        self.calls.append({"audio": audio, **kwargs})
        segs = [FakeSegment(a, b, t) for a, b, t in self.by_file[audio]]
        return segs, None


def make(model: FakeModel) -> Transcriber:
    return Transcriber(Settings(_env_file=None), model=model)  # pyright: ignore[reportCallIssue]


def test_merges_both_tracks_by_start_time_and_drops_empty_text() -> None:
    mic = FIXTURES_DIR / "tone_mono_2s.wav"
    sys_ = FIXTURES_DIR / "tone_mono_0_3s.wav"
    model = FakeModel(
        {
            str(mic): [(0.0, 1.0, " oi "), (5.0, 6.0, "tudo bem?")],
            str(sys_): [(2.0, 3.0, "olá"), (4.0, 4.5, "   ")],
        }
    )

    result = make(model).transcribe_call(mic, sys_)

    assert result == [
        Utterance("You", 0.0, 1.0, "oi"),
        Utterance("System", 2.0, 3.0, "olá"),
        Utterance("You", 5.0, 6.0, "tudo bem?"),
    ]


def test_uses_vad_and_portuguese() -> None:
    model = FakeModel({str(WAV): []})

    make(model).transcribe_file(WAV, "Mic")

    assert model.calls[0]["vad_filter"] is True
    assert model.calls[0]["language"] == "pt"


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        make(FakeModel({})).transcribe_file(tmp_path / "nope.wav", "Mic")


def test_format_transcript() -> None:
    text = format_transcript([Utterance("You", 65.4, 70.0, "oi")])

    assert text == "[01:05] You: oi"


def test_preload_cuda_libs_is_a_noop_when_the_wheels_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from staff_notes.transcription import transcript

    loaded: list[str] = []

    def no_wheel(name: str) -> None:
        return None

    def fake_cdll(path: str, **_kwargs: object) -> None:
        loaded.append(path)

    monkeypatch.setattr(importlib.util, "find_spec", no_wheel)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    transcript._preload_cuda_libs()

    assert loaded == []


def test_transcribe_file_sends_the_batching_options_and_labels_the_speaker() -> None:
    model = FakeModel({str(WAV): [(1.0, 2.0, "  oi  ")]})

    result = make(model).transcribe_file(WAV, "Mic")

    assert result == [Utterance("Mic", 1.0, 2.0, "oi")]
    assert model.calls[0] == {
        "audio": str(WAV),
        "language": "pt",
        "batch_size": 16,
        "vad_filter": True,
        "condition_on_previous_text": False,
    }


def test_the_language_can_be_changed_and_auto_detected() -> None:
    model = FakeModel({str(WAV): []})

    Transcriber(Settings(_env_file=None), language="en", model=model).transcribe_file(WAV, "x")  # pyright: ignore[reportCallIssue]
    Transcriber(Settings(_env_file=None), language=None, model=model).transcribe_file(WAV, "x")  # pyright: ignore[reportCallIssue]

    assert [c["language"] for c in model.calls] == ["en", None]


def test_the_missing_file_error_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nope.wav"):
        make(FakeModel({})).transcribe_file(tmp_path / "nope.wav", "Mic")


def test_transcriber_uses_the_cached_settings_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_MODEL_SIZE", "tiny")

    assert Transcriber(model=FakeModel({}))._settings.local_model_size == "tiny"


def test_format_transcript_uses_minutes_without_wrapping_at_the_hour() -> None:
    lines = format_transcript(
        [Utterance("A", 59.9, 60.0, "a"), Utterance("B", 3725.0, 3726.0, "b")]
    ).splitlines()

    assert lines == ["[00:59] A: a", "[62:05] B: b"]


def test_format_transcript_of_nothing_is_empty() -> None:
    assert format_transcript([]) == ""


def test_preload_loads_cublas_then_cudnn_with_global_symbols(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from staff_notes.transcription import transcript

    for package, lib in (("cublas", "libcublas.so.12"), ("cudnn", "libcudnn.so.9")):
        (tmp_path / package / "lib").mkdir(parents=True)
        (tmp_path / package / "lib" / lib).touch()
    asked: list[str] = []
    loaded: list[tuple[str, int]] = []

    def find_spec(name: str) -> ModuleSpec:
        asked.append(name)
        spec = ModuleSpec(name, None)
        spec.submodule_search_locations = [str(tmp_path / name.removeprefix("nvidia."))]
        return spec

    def fake_cdll(path: str, mode: int) -> None:
        loaded.append((path, mode))

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    transcript._preload_cuda_libs()

    assert asked == ["nvidia.cublas", "nvidia.cudnn"]
    assert loaded == [
        (str(tmp_path / "cublas/lib/libcublas.so.12"), ctypes.RTLD_GLOBAL),
        (str(tmp_path / "cudnn/lib/libcudnn.so.9"), ctypes.RTLD_GLOBAL),
    ]


def test_preload_skips_a_wheel_without_the_library_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from staff_notes.transcription import transcript

    loaded: list[str] = []

    def find_spec(name: str) -> ModuleSpec:
        spec = ModuleSpec(name, None)
        spec.submodule_search_locations = [str(tmp_path)]  # exists, but has no lib/ inside
        return spec

    def fake_cdll(path: str, mode: int) -> None:
        loaded.append(path)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    transcript._preload_cuda_libs()

    assert loaded == []


def test_preload_skips_a_namespace_without_locations(monkeypatch: pytest.MonkeyPatch) -> None:
    from staff_notes.transcription import transcript

    loaded: list[str] = []

    def find_spec(name: str) -> ModuleSpec:
        return ModuleSpec(name, None)  # submodule_search_locations is None

    def fake_cdll(path: str, mode: int) -> None:
        loaded.append(path)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    transcript._preload_cuda_libs()

    assert loaded == []


def test_preload_still_loads_cudnn_when_cublas_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from staff_notes.transcription import transcript

    (tmp_path / "cudnn" / "lib").mkdir(parents=True)
    (tmp_path / "cudnn" / "lib" / "libcudnn.so.9").touch()
    loaded: list[str] = []

    def find_spec(name: str) -> ModuleSpec | None:
        if name == "nvidia.cublas":
            return None
        spec = ModuleSpec(name, None)
        spec.submodule_search_locations = [str(tmp_path / "cudnn")]
        return spec

    def fake_cdll(path: str, mode: int) -> None:
        loaded.append(path)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    transcript._preload_cuda_libs()

    assert loaded == [str(tmp_path / "cudnn/lib/libcudnn.so.9")]
