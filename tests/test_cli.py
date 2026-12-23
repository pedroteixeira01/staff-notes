# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false
# pyright: reportUnusedParameter=false
from pathlib import Path

import pytest
from typer.testing import CliRunner

from staff_notes import cli
from staff_notes.transcription.transcript import Transcriber, Utterance
from tests.conftest import FIXTURES_DIR

runner = CliRunner()
MIC = FIXTURES_DIR / "tone_mono_2s.wav"
SYS = FIXTURES_DIR / "tone_mono_0_3s.wav"


def fake_summarize(text: str, settings: object = None) -> str:
    return f"S:{text.strip()}"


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
    out = tmp_path / "a" / "b" / "t.txt"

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
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", fake_summarize)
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
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", fake_summarize)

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


def test_python_m_staff_notes_runs_the_cli() -> None:
    import subprocess
    import sys

    result = subprocess.run(  # noqa: S603 - fixed arguments
        [sys.executable, "-m", "staff_notes", "--help"], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0
    assert "transcribe" in result.stdout


class RecordingRecorder:
    """Fake recorder that hands back the fixtures and remembers the requested duration."""

    durations: list[float | None] = []  # noqa: RUF012 - reset by the fixture below

    def rec_all(self, duration: float | None) -> tuple[Path, Path]:
        self.durations.append(duration)
        return MIC, SYS


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> type[RecordingRecorder]:
    RecordingRecorder.durations = []
    monkeypatch.setattr("staff_notes.audio.recorder.create_recorder", RecordingRecorder)
    return RecordingRecorder


def test_record_without_duration_tells_you_how_to_stop(recorder: type[RecordingRecorder]) -> None:
    result = runner.invoke(cli.app, ["record"])

    assert result.output.splitlines()[0] == "Recording... press Ctrl+C to stop."
    assert recorder.durations == [None]


def test_record_with_duration_does_not_mention_ctrl_c(recorder: type[RecordingRecorder]) -> None:
    result = runner.invoke(cli.app, ["record", "--duration", "2"])

    assert result.output.splitlines()[0] == "Recording..."


def test_record_rejects_a_duration_below_one_second(recorder: type[RecordingRecorder]) -> None:
    result = runner.invoke(cli.app, ["record", "--duration", "0.5"])

    assert result.exit_code != 0
    assert recorder.durations == []


def test_transcribe_reports_where_the_transcript_was_saved(tmp_path: Path) -> None:
    out = tmp_path / "t.txt"

    result = runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS), "-o", str(out)])

    assert f"Transcript saved to {out}" in result.output


@pytest.mark.parametrize(("args", "expected"), [([], "pt"), (["--language", "en"], "en")])
def test_transcribe_passes_the_language_to_the_transcriber(
    monkeypatch: pytest.MonkeyPatch, args: list[str], expected: str
) -> None:
    seen: list[str | None] = []

    def fake_init(
        self: Transcriber,
        settings: object = None,
        *,
        language: str | None = "pt",
        model: object = None,
    ) -> None:
        seen.append(language)

    monkeypatch.setattr(Transcriber, "__init__", fake_init)

    runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS), *args])

    assert seen == [expected]


def test_gpu_failure_goes_to_stderr_and_mentions_the_gpu_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(self: Transcriber, mic: Path | str, sys_: Path | str) -> list[Utterance]:
        raise RuntimeError("no cuda")

    monkeypatch.setattr(Transcriber, "transcribe_call", boom)
    monkeypatch.setenv("LOCAL_AI_DEVICE", "cuda")

    result = runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS)])

    assert result.stdout == ""
    assert result.stderr.startswith("GPU transcription failed: no cuda\n")
    hint = "Install the GPU libraries (uv sync --extra gpu) or set LOCAL_AI_DEVICE=cpu and "
    hint += "LOCAL_MODEL_COMPUTE_TYPE=int8 to run on the CPU.\n"
    assert result.stderr.endswith(hint)


def test_summarize_reports_where_the_summary_was_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transcript = tmp_path / "t.txt"
    transcript.write_text("x", encoding="utf-8")
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", fake_summarize)
    out = tmp_path / "s.md"

    result = runner.invoke(cli.app, ["summarize", str(transcript), "-o", str(out)])

    assert "Summarizing..." in result.output
    assert f"Summary saved to {out}" in result.output


def test_summarize_prints_the_summary_when_there_is_no_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transcript = tmp_path / "t.txt"
    transcript.write_text("x", encoding="utf-8")
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", fake_summarize)

    result = runner.invoke(cli.app, ["summarize", str(transcript)])

    assert "S:x" in result.output
    assert "saved" not in result.output


def test_summarize_errors_go_to_stderr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from staff_notes.summary.summarizer import SummaryError

    def down(text: str, settings: object = None) -> str:
        raise SummaryError("server down")

    transcript = tmp_path / "t.txt"
    transcript.write_text("x", encoding="utf-8")
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", down)

    result = runner.invoke(cli.app, ["summarize", str(transcript)])

    assert result.stdout == "Summarizing...\n"
    assert result.stderr == "server down\n"


def test_run_transcribes_and_does_not_summarize_by_default(
    recorder: type[RecordingRecorder], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []

    def spy(text: str, settings: object = None) -> str:
        calls.append(text)
        return "S"

    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", spy)

    result = runner.invoke(cli.app, ["run", "-o", str(tmp_path / "t.txt")])

    assert "Transcribing..." in result.output
    assert calls == []
    assert recorder.durations == [None]


def test_run_with_summary_saves_it_with_the_recording_stamp(
    recorder: type[RecordingRecorder], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mic = tmp_path / "host_record_2026-12-23_10-00-00.wav"
    mic.write_bytes(MIC.read_bytes())

    class Rec:
        def rec_all(self, duration: float | None) -> tuple[Path, Path]:
            return mic, SYS

    monkeypatch.setattr("staff_notes.audio.recorder.create_recorder", Rec)
    monkeypatch.setattr("staff_notes.summary.summarizer.summarize", fake_summarize)
    monkeypatch.setenv("SUMMARIZE_OUTPUT_PATH", str(tmp_path / "sum"))

    result = runner.invoke(cli.app, ["run", "--summary", "-o", str(tmp_path / "t.txt")])

    assert result.exit_code == 0
    assert (tmp_path / "sum" / "summary_2026-12-23_10-00-00.md").read_text(
        encoding="utf-8"
    ) == "S:[00:00] You: oi\n"


def test_run_forwards_duration_and_language(
    recorder: type[RecordingRecorder], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[str | None] = []

    def fake_init(
        self: Transcriber,
        settings: object = None,
        *,
        language: str | None = "pt",
        model: object = None,
    ) -> None:
        seen.append(language)

    monkeypatch.setattr(Transcriber, "__init__", fake_init)

    runner.invoke(
        cli.app, ["run", "--duration", "7", "--language", "es", "-o", str(tmp_path / "t.txt")]
    )

    assert recorder.durations == [7]
    assert seen == ["es"]


def test_transcribe_hands_both_tracks_to_the_transcriber(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Path | str, Path | str]] = []

    def spy(self: Transcriber, mic: Path | str, sys_: Path | str) -> list[Utterance]:
        seen.append((mic, sys_))
        return []

    monkeypatch.setattr(Transcriber, "transcribe_call", spy)

    runner.invoke(cli.app, ["transcribe", str(MIC), str(SYS)])

    assert seen == [(MIC, SYS)]
