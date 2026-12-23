# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false
from pathlib import Path

import pytest
from typer.testing import CliRunner

from staff_notes import cli
from staff_notes.transcription.transcript import Transcriber, Utterance
from tests.conftest import FIXTURES_DIR

runner = CliRunner()
MIC = FIXTURES_DIR / "tone_mono_2s.wav"
SYS = FIXTURES_DIR / "tone_mono_0_3s.wav"


@pytest.fixture(autouse=True)
def fake_transcriber(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_call(self: Transcriber, mic: Path | str, sys_: Path | str) -> list[Utterance]:
        return [Utterance("You", 0.0, 1.0, "oi")]

    monkeypatch.setattr(Transcriber, "transcribe_call", fake_call)


def test_transcribe_prints_when_no_output_is_configured() -> None:
    result = runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS)])

    assert result.exit_code == 0
    assert "[00:00] You: oi" in result.output


def test_transcribe_writes_the_output_file(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "t.txt"

    result = runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS), "-o", str(out)])

    assert result.exit_code == 0
    assert out.read_text(encoding="utf-8") == "[00:00] You: oi\n"


def test_transcribe_uses_the_configured_directory_and_recording_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRANSCRIPT_OUTPUT_PATH", str(tmp_path))
    mic = tmp_path / "host_record_2026-12-17_23-38-02.wav"
    mic.write_bytes(MIC.read_bytes())

    result = runner.invoke(cli.app, ["transcribe", str(mic), str(SYS)])

    assert result.exit_code == 0
    assert (tmp_path / "transcript_2026-12-17_23-38-02.txt").exists()


def test_transcribe_rejects_a_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["transcribe", str(tmp_path / "x.wav"), str(SYS)])

    assert result.exit_code != 0


def test_record_prints_both_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class FakeRecorder:
        def rec_all(self, duration: float | None) -> tuple[Path, Path]:
            assert duration == 5
            return tmp_path / "m.wav", tmp_path / "s.wav"

    monkeypatch.setattr("staff_notes.audio.recorder.create_recorder", FakeRecorder)

    result = runner.invoke(cli.app, ["record", "--duration", "5"])

    assert result.exit_code == 0
    assert f"mic: {tmp_path / 'm.wav'}" in result.output
    assert f"sys: {tmp_path / 's.wav'}" in result.output


def test_transcribe_explains_how_to_fall_back_to_cpu_when_the_gpu_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(self: Transcriber, mic: Path | str, sys_: Path | str) -> list[Utterance]:
        raise RuntimeError("Library libcublas.so.12 is not found")

    monkeypatch.setattr(Transcriber, "transcribe_call", boom)
    monkeypatch.setenv("LOCAL_AI_DEVICE", "cuda")

    result = runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS)])

    assert result.exit_code == 1
    assert "libcublas" in result.output
    assert "LOCAL_AI_DEVICE=cpu" in result.output


def test_transcribe_does_not_hide_errors_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self: Transcriber, mic: Path | str, sys_: Path | str) -> list[Utterance]:
        raise RuntimeError("something else")

    monkeypatch.setattr(Transcriber, "transcribe_call", boom)
    monkeypatch.setenv("LOCAL_AI_DEVICE", "cpu")

    result = runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS)])

    assert isinstance(result.exception, RuntimeError)


def test_run_records_then_transcribes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class FakeRecorder:
        def rec_all(self, duration: float | None) -> tuple[Path, Path]:
            assert duration == 3
            return MIC, SYS

    monkeypatch.setattr("staff_notes.audio.recorder.create_recorder", FakeRecorder)
    out = tmp_path / "t.txt"

    result = runner.invoke(cli.app, ["run", "--duration", "3", "-o", str(out)])

    assert result.exit_code == 0
    assert out.read_text(encoding="utf-8") == "[00:00] You: oi\n"


def test_summarize_saves_the_summary_next_to_the_requested_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transcript = tmp_path / "transcript_2026-12-23.txt"
    transcript.write_text("[00:00] You: oi\n", encoding="utf-8")
    monkeypatch.setattr(
        "staff_notes.summary.summarizer.summarize", lambda text, settings=None: f"S:{text.strip()}"
    )
    out = tmp_path / "s.md"

    result = runner.invoke(cli.app, ["summarize", str(transcript), "-o", str(out)])

    assert result.exit_code == 0
    assert out.read_text(encoding="utf-8") == "S:[00:00] You: oi\n"


def test_summarize_uses_the_configured_directory_and_stamp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transcript = tmp_path / "transcript_2026-12-23.txt"
    transcript.write_text("x", encoding="utf-8")
    monkeypatch.setenv("SUMMARIZE_OUTPUT_PATH", str(tmp_path / "sum"))
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", lambda *_a, **_k: "S")

    result = runner.invoke(cli.app, ["summarize", str(transcript)])

    assert result.exit_code == 0
    assert (tmp_path / "sum" / "summary_2026-12-23.md").exists()


def test_summarize_shows_a_short_error_when_the_llm_server_is_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from staff_notes.summary.summarizer import SummaryError

    def down(*_a: object, **_k: object) -> str:
        raise SummaryError("Could not reach the LLM server")

    transcript = tmp_path / "t.txt"
    transcript.write_text("x", encoding="utf-8")
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", down)

    result = runner.invoke(cli.app, ["summarize", str(transcript)])

    assert result.exit_code == 1
    assert "Could not reach the LLM server" in result.output
