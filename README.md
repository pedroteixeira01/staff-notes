🇺🇸 English | [🇧🇷 Português](README.pt-BR.md)

# Staff Notes

![Python](https://img.shields.io/badge/python-3.12+-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-in%20development-orange)

Staff Notes is a command-line tool that records your meetings and
generates transcripts 100% locally, using Whisper.

<!-- TODO: a GIF or screenshot of the terminal recording/transcribing beats this paragraph -->

## Key Features
- Captures microphone and system audio on separate tracks
- Offline transcription with faster-whisper, with good support for Portuguese
- Basic speaker identification (mic track vs. other participants)
- Output in Markdown/JSON, with timestamps
- Privacy: no audio leaves your machine

## Project Status

Early development — the CLI interface may still change.

| Feature              | Linux | Windows | macOS |
| -------------------- | :---: | :-----: | :---: |
| Microphone recording |  🚧   |   🚧    |  🚧   |
| System audio capture |  🚧   |   🚧    |  🚧   |
| Transcription        |  🚧   |   🚧    |  🚧   |

✅ works · 🚧 in progress · ❌ not supported

## How It Works

```mermaid
flowchart LR
    Mic[Microphone] --> Rec[Recorder]
    Sys[System audio] --> Rec
    Rec --> WAV[(.wav tracks)]
    WAV --> Whisper[faster-whisper]
    Whisper --> Spk[Speaker identification<br/>mic vs. others]
    Spk --> Out[Markdown / JSON<br/>with timestamps]
```

Everything runs on your machine: audio is recorded to local `.wav` files and the
Whisper model runs offline.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- **Linux:** PortAudio (`sudo dnf install portaudio` or `sudo apt install libportaudio2`)
  <!-- TODO: PipeWire/PulseAudio for system audio capture? -->
- **Windows:** <!-- TODO -->
- **macOS:** <!-- TODO: virtual device (e.g. BlackHole) for system audio? -->

## Installation

```bash
# TODO: replace with the real repository URL
uv tool install git+https://github.com/<user>/staff-notes
```

## Usage

```bash
staff-notes record               # records microphone + system audio
staff-notes transcribe meet.wav  # generates the transcript
```

<!-- TODO: options table for each command (e.g. --output-dir, --model, --format) -->

### Sample Output

<!-- TODO: proposed format, update once implemented -->
```markdown
## Meeting — 2026-10-30 14:00

**[00:00:03] You:** Good morning, shall we start?
**[00:00:06] Others:** Morning! Can you share your screen?
```

## Tech Stack

| Technology                                                   | Purpose                          |
| ------------------------------------------------------------ | -------------------------------- |
| [Typer](https://typer.tiangolo.com/)                         | Command-line interface           |
| [sounddevice](https://python-sounddevice.readthedocs.io/)    | Audio capture (PortAudio)        |
| [soundfile](https://python-soundfile.readthedocs.io/)        | Reading and writing `.wav`       |
| [NumPy](https://numpy.org/)                                  | Audio buffer handling            |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper)  | Offline transcription *(planned)* |

## Development

### Setup

```bash
git clone https://github.com/pedroteixeira01/staff-notes
cd staff-notes
uv sync
uv run staff-notes --help
```

The repository ships a VSCode configuration in `.vscode/`. Install the
recommended extensions (Ruff and BasedPyright) to get the same rules as
`pyproject.toml` in the editor.

### Code Quality

```bash
uv run ruff check .     # lint
uv run ruff format .    # format
uv run basedpyright     # type check
```

### Tests

```bash
uv run pytest
```

<!-- TODO: how to test recording without a microphone (mock sounddevice? .wav fixtures in tests/?) -->

### Project Structure

```
src/staff_notes/
├── cli.py            # Typer commands
├── __main__.py       # enables `python -m staff_notes`
└── audio/
    ├── base.py       # RecorderInterface (base class)
    ├── recorder.py   # picks the implementation per operating system
    └── linux.py      # Linux implementation
```

### Architecture

Each operating system captures system audio differently, so recording sits
behind a common interface:

```mermaid
classDiagram
    class RecorderInterface {
        <<abstract>>
        +rec_mic() Path
        +rec_os_sound()*
    }
    RecorderInterface <|-- LinuxRecorder
    RecorderInterface <|-- WindowsRecorder
    RecorderInterface <|-- MacRecorder
```

More details in [docs/](docs/). <!-- TODO: docs/architecture.md with sequence and state diagrams -->

## Roadmap

- [ ] Record microphone
- [ ] Record system audio (Linux, Windows, macOS)
- [ ] Transcription with faster-whisper
- [ ] Per-track speaker identification
- [ ] Export to Markdown and JSON

## Contributing

<!-- TODO: branch/PR flow, commit convention (history uses Conventional Commits: `feat:`, `fix:`...) -->

## License

Distributed under the MIT License. See [LICENSE](LICENSE).
