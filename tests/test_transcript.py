# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false
from dataclasses import dataclass
from pathlib import Path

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
    monkeypatch.setattr(transcript.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(transcript.ctypes, "CDLL", lambda path, **_: loaded.append(path))

    transcript._preload_cuda_libs()

    assert loaded == []
