from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _emit(text: str, output: Path | None, label: str) -> None:
    """Print ``text``, or save it to ``output`` when there is one."""
    if output is None:
        typer.echo(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    _ = output.write_text(text + "\n", encoding="utf-8")
    typer.echo(f"{label} saved to {output}")


def _summarize(text: str, output: Path | None, stamp: str) -> None:
    from staff_notes.config import Settings
    from staff_notes.summary.summarizer import SummaryError, summarize

    settings = Settings.get_settings()
    if output is None and settings.summarize_output_path:
        output = Path(settings.summarize_output_path).expanduser() / f"summary_{stamp}.md"
    typer.echo("Summarizing...")
    try:
        summary = summarize(text, settings)
    except SummaryError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    _emit(summary, output, "Summary")


def _record(duration: float | None) -> tuple[Path, Path]:
    from staff_notes.audio.recorder import create_recorder

    typer.echo("Recording... press Ctrl+C to stop." if duration is None else "Recording...")
    return create_recorder().rec_all(duration)


@app.command()
def record(
    duration: Annotated[
        float | None, typer.Option(min=1, help="Seconds to record. Default: until Ctrl+C.")
    ] = None,
) -> None:
    """Record the microphone and the system sound into two WAV files."""
    mic, sys_ = _record(duration)
    typer.echo(f"mic: {mic}\nsys: {sys_}")


def _transcribe(mic: Path, sys_: Path, output: Path | None, language: str) -> str:
    # Imported here so `record` and `--help` do not pay for loading faster-whisper.
    from staff_notes.config import Settings
    from staff_notes.transcription.transcript import Transcriber, format_transcript

    settings = Settings.get_settings()
    try:
        utterances = Transcriber(settings, language=language).transcribe_call(mic, sys_)
    except RuntimeError as exc:
        if settings.local_ai_device != "cuda":
            raise
        # Typically missing CUDA libraries (libcublas/libcudnn): point to the gpu extra or the CPU.
        hint = (
            "Install the GPU libraries (uv sync --extra gpu) or set LOCAL_AI_DEVICE=cpu and "
            "LOCAL_MODEL_COMPUTE_TYPE=int8 to run on the CPU."
        )
        typer.echo(f"GPU transcription failed: {exc}\n{hint}", err=True)
        raise typer.Exit(1) from exc
    text = format_transcript(utterances)

    if output is None and settings.transcript_output_path:
        # Same stamp as the recording: host_record_<stamp>.wav -> transcript_<stamp>.txt
        stamp = mic.stem.removeprefix("host_record_")
        output = Path(settings.transcript_output_path).expanduser() / f"transcript_{stamp}.txt"

    _emit(text, output, "Transcript")
    return text


@app.command()
def transcribe(
    mic: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Microphone WAV.")],
    sys_: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="System sound WAV.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Text file to write. Default: transcript_output_path."),
    ] = None,
    language: Annotated[str, typer.Option(help="Spoken language code.")] = "pt",
) -> None:
    """Transcribe both tracks into one timeline."""
    _ = _transcribe(mic, sys_, output, language)


@app.command()
def summarize(
    transcript: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Transcript file.")
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Markdown file to write. Default: summarize_output_path."
        ),
    ] = None,
) -> None:
    """Summarize a transcript with the local LLM server (e.g. ramalama)."""
    stamp = transcript.stem.removeprefix("transcript_")
    _summarize(transcript.read_text(encoding="utf-8"), output, stamp)


@app.command()
def run(
    duration: Annotated[
        float | None, typer.Option(min=1, help="Seconds to record. Default: until Ctrl+C.")
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Text file to write. Default: transcript_output_path."),
    ] = None,
    language: Annotated[str, typer.Option(help="Spoken language code.")] = "pt",
    summary: Annotated[
        bool, typer.Option("--summary", help="Also summarize the transcript.")
    ] = False,
) -> None:
    """Record, then transcribe (and optionally summarize), in one go."""
    mic, sys_ = _record(duration)
    typer.echo("Transcribing...")
    text = _transcribe(mic, sys_, output, language)
    if summary:
        _summarize(text, None, mic.stem.removeprefix("host_record_"))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
