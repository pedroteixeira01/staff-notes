🇺🇸 English | [🇧🇷 Português](README.pt-BR.md)

# Staff Notes

![Python](https://img.shields.io/badge/python-3.12+-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-in%20development-orange)

Staff Notes is a command-line tool that records your meetings, transcribes them
and (optionally) summarizes them, 100% locally: Whisper for the transcript and a
local LLM server for the summary.

<!-- TODO: a GIF or screenshot of the terminal recording/transcribing beats this paragraph -->

## Key Features
- Captures microphone and system audio on separate tracks
- Offline transcription with faster-whisper (GPU or CPU), with good support for Portuguese
- Basic speaker labels: `You` (microphone track) vs. `System` (everyone else)
- Timestamped transcript, merged from both tracks into a single timeline
- Optional summary (summary, decisions, next steps) from a local LLM server
- Privacy: no audio or text leaves your machine

## Project Status

Early development — the CLI interface may still change.

| Feature              | Linux | Windows | macOS |
| -------------------- | :---: | :-----: | :---: |
| Microphone recording |  ✅   |   🚧    |  🚧   |
| System audio capture |  🚧   |   🚧    |  🚧   |
| Transcription        |  ✅   |   🚧    |  🚧   |
| Summary (local LLM)  |  🚧   |   🚧    |  🚧   |

✅ works · 🚧 in progress · ❌ not supported

Notes:
- Transcription only needs faster-whisper, so it should work elsewhere, but it has been
  tested on Linux only (on macOS there is no CUDA: set `LOCAL_AI_DEVICE=cpu`).
- System audio capture on Linux is implemented and covered by unit tests, but it has not been
  verified end to end with real audio yet.
- The summary is implemented and unit-tested, but not yet tried against a real LLM server.

## How It Works

```mermaid
flowchart LR
    Mic[Microphone] --> Rec[Recorder]
    Sys[System audio] --> Rec
    Rec --> WAV[(2 .wav tracks)]
    WAV --> Whisper[faster-whisper]
    Whisper --> Merge[Merge by time<br/>You / System]
    Merge --> Txt[Transcript .txt]
    Txt -.-> LLM[Local LLM server<br/>OpenAI-compatible API]
    LLM -.-> Sum[Summary .md]
```

Everything runs on your machine: audio is recorded to local `.wav` files, the
Whisper model runs offline, and the summary is requested from a server on `localhost`.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- **Linux:** PortAudio (`sudo dnf install portaudio` or `sudo apt install libportaudio2`).
  System audio is captured from the PulseAudio/PipeWire monitor of the default output.
  <!-- TODO: confirm the PipeWire/PulseAudio requirements -->
- **Windows:** <!-- TODO -->
- **macOS:** <!-- TODO: virtual device (e.g. BlackHole) for system audio? -->
- **GPU (optional):** an NVIDIA GPU with a recent driver, plus the `gpu` extra (see
  [Installation](#installation)). The extra installs the CUDA libraries (cuBLAS and cuDNN)
  inside the virtual environment, so no CUDA toolkit is needed. Without a GPU, set
  `LOCAL_AI_DEVICE=cpu` (see [Configuration](#configuration)).
- **Summary (optional):** a local server that speaks the OpenAI chat API, such as
  [ramalama](https://github.com/containers/ramalama), llama.cpp's `llama-server` or Ollama.

## Installation

```bash
uv tool install git+https://github.com/pedroteixeira01/staff-notes
# with an NVIDIA GPU (installs the CUDA libraries):
uv tool install "staff-notes[gpu] @ git+https://github.com/pedroteixeira01/staff-notes"
```

The Whisper model is downloaded the first time you transcribe (`large-v3-turbo` by default).

## Usage

```bash
staff-notes record                       # records microphone + system audio until Ctrl+C
staff-notes transcribe mic.wav sys.wav   # transcribes both tracks into one timeline
staff-notes summarize transcript.txt     # summarizes a transcript with the local LLM
staff-notes run --summary                # record, transcribe and summarize in one go
```

| Command      | Options                                                                          |
| ------------ | -------------------------------------------------------------------------------- |
| `record`     | `--duration SECONDS` (default: until Ctrl+C)                                     |
| `transcribe` | `MIC SYS` (WAV files), `-o/--output FILE`, `--language` (default `pt`)           |
| `summarize`  | `TRANSCRIPT` (text file), `-o/--output FILE`                                     |
| `run`        | `--duration`, `-o/--output`, `--language`, `--summary`                           |

Recordings are named `host_record_<timestamp>.wav` (microphone) and
`sys_record_<timestamp>.wav` (system audio), and are saved in `RECORD_OUTPUT_PATH`
(the current directory by default). Without `-o`, the transcript is printed unless
`TRANSCRIPT_OUTPUT_PATH` is set; the same goes for `SUMMARIZE_OUTPUT_PATH` and the summary.

### Sample Output

Transcript:

```text
[00:03] You: Good morning, shall we start?
[00:06] System: Morning! Can you share your screen?
```

Summary (Markdown, in Portuguese for now):

```markdown
## Resumo
...
## Decisões
...
## Próximos passos
...
```

### Summary server

The summary is requested from `LLM_URL` (default `http://localhost:8080`) using the
`/v1/chat/completions` endpoint. A small model is enough: for example
Qwen3-4B-Instruct-2507 (`Q5_K_M`, about 3 GB), served with ramalama:

```bash
ramalama serve --port 8080 --ctx-size 16384 \
  hf://unsloth/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q5_K_M.gguf
```

The whole transcript is sent in a single request, so it has to fit the server context
(`--ctx-size`). If it does not, the server answers with an error and the command suggests
raising it. Splitting very long meetings into chunks is not implemented yet.

## Configuration

Settings are read from environment variables or from `~/.config/staff-notes/.env`.

| Variable                   | Default                         | Description                                          |
| -------------------------- | ------------------------------- | ---------------------------------------------------- |
| `FREQUENCY`                | `16000`                         | Sample rate (Hz) of the recordings                   |
| `BLOCK_SIZE`               | `1024`                          | Frames read per iteration                            |
| `MIC_DEVICE`               | system default                  | Microphone index or name (`python -m sounddevice` lists them) |
| `RECORD_OUTPUT_PATH`       | `.`                             | Directory for the `.wav` files                       |
| `LOCAL_AI_DEVICE`          | `cuda`                          | `cuda` or `cpu`                                      |
| `LOCAL_MODEL_SIZE`         | `large-v3-turbo`                | `tiny`, `base`, `small`, `medium`, `large-v3-turbo`, `large-v3` |
| `LOCAL_MODEL_COMPUTE_TYPE` | `int8_float16`                  | Use `int8` on the CPU                                |
| `TRANSCRIPT_OUTPUT_PATH`   | unset (print)                   | Directory for the transcripts                        |
| `SUMMARIZE_OUTPUT_PATH`    | unset (print)                   | Directory for the summaries                          |
| `LLM_URL`                  | `http://localhost:8080`         | Local LLM server                                     |
| `LLM_AI_MODEL`             | `Qwen3-4B-Instruct-2507-Q5_K_M` | Model name sent to the server                        |

Running on the CPU:

```bash
# ~/.config/staff-notes/.env
LOCAL_AI_DEVICE=cpu
LOCAL_MODEL_COMPUTE_TYPE=int8
```

## Tech Stack

| Technology                                                   | Purpose                                   |
| ------------------------------------------------------------ | ----------------------------------------- |
| [Typer](https://typer.tiangolo.com/)                         | Command-line interface                    |
| [sounddevice](https://python-sounddevice.readthedocs.io/)    | Microphone capture (PortAudio)            |
| [SoundCard](https://github.com/bastibe/SoundCard)            | System audio capture on Linux (loopback)  |
| [soundfile](https://python-soundfile.readthedocs.io/)        | Reading and writing `.wav`                |
| [NumPy](https://numpy.org/)                                  | Audio buffer handling                     |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper)  | Offline transcription                     |
| [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | Configuration            |

## Development

### Setup

```bash
git clone https://github.com/pedroteixeira01/staff-notes
cd staff-notes
uv sync                  # add --extra gpu if you have an NVIDIA GPU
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
uv run mutmut run       # mutation tests (audio, transcription, summary and settings)
```

No test needs a microphone, a GPU or a model: `sounddevice`, `soundcard` and the
Whisper model are replaced by fakes (see `tests/conftest.py`), fed with the small
`.wav` files in `tests/fixtures/` (regenerate them with `tests/fixtures/make_fixtures.py`).

### Project Structure

```
src/staff_notes/
├── __main__.py         # enables `python -m staff_notes`
├── cli.py              # Typer commands: record, transcribe, summarize, run
├── config.py           # Settings (pydantic-settings)
├── audio/
│   ├── base.py         # RecorderInterface (base class)
│   ├── recorder.py     # picks the implementation per operating system
│   └── linux.py        # Linux implementation
├── transcription/
│   └── transcript.py   # Transcriber (faster-whisper) and transcript formatting
└── summary/
    └── summarizer.py   # summary through an OpenAI-compatible server
```

### Architecture

Each operating system captures system audio differently, so recording sits
behind a common interface:

```mermaid
classDiagram
    class RecorderInterface {
        <<abstract>>
        +rec_mic(stop) Path
        +rec_sys(stop) Path
        +rec_all(duration) tuple
        #_open_sys_source()*
    }
    RecorderInterface <|-- LinuxRecorder
    RecorderInterface <|-- WindowsRecorder
    RecorderInterface <|-- MacRecorder
```

`WindowsRecorder` and `MacRecorder` are not implemented yet.

More details in [docs/](docs/). <!-- TODO: docs/architecture.md with sequence and state diagrams -->

## Roadmap

- [x] Record microphone
- [x] Record system audio on Linux
- [ ] Record system audio on Windows and macOS
- [x] Transcription with faster-whisper (GPU and CPU)
- [x] Per-track speaker labels (`You` / `System`)
- [x] Summary with a local LLM (to be validated against a real server)
- [ ] Summary of very long meetings (split into chunks)
- [ ] Export to Markdown and JSON
- [x] Optional `gpu` extra, so the CUDA libraries are not installed on machines without a GPU

## Contributing

<!-- TODO: branch/PR flow, commit convention (history uses Conventional Commits: `feat:`, `fix:`...) -->

## License

Distributed under the MIT License. See [LICENSE](LICENSE).
