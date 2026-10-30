[🇺🇸 English](README.md) | 🇧🇷 Português

# Staff Notes

![Python](https://img.shields.io/badge/python-3.12+-blue)
![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)
![Status](https://img.shields.io/badge/status-em%20desenvolvimento-orange)

Staff Notes é uma ferramenta de linha de comando que grava suas reuniões e
gera transcrições de forma 100% local, usando Whisper.

<!-- TODO: um GIF ou print do terminal gravando/transcrevendo vale mais que este parágrafo -->

## Principais recursos
- Captura microfone e áudio do sistema em trilhas separadas
- Transcrição offline com faster-whisper, com bom suporte a português
- Identificação básica de quem falou (trilha do mic vs. demais participantes)
- Saída em Markdown/JSON, com timestamps
- Privacidade: nenhum áudio sai da sua máquina

## Status do projeto

Em desenvolvimento inicial — a interface da CLI ainda pode mudar.

| Recurso                  | Linux | Windows | macOS |
| ------------------------ | :---: | :-----: | :---: |
| Gravação do microfone    |  🚧   |   🚧    |  🚧   |
| Gravação do áudio do SO  |  🚧   |   🚧    |  🚧   |
| Transcrição              |  🚧   |   🚧    |  🚧   |

✅ funciona · 🚧 em andamento · ❌ não suportado

## Como funciona

```mermaid
flowchart LR
    Mic[Microfone] --> Rec[Recorder]
    Sys[Áudio do sistema] --> Rec
    Rec --> WAV[(Faixas .wav)]
    WAV --> Whisper[faster-whisper]
    Whisper --> Spk[Identificação de falante<br/>mic vs. outros]
    Spk --> Out[Markdown / JSON<br/>com timestamps]
```

Tudo acontece na sua máquina: o áudio é gravado em arquivos `.wav` locais e o
modelo Whisper roda offline.

## Requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- **Linux:** PortAudio (`sudo dnf install portaudio` ou `sudo apt install libportaudio2`)
  <!-- TODO: PipeWire/PulseAudio para capturar o áudio do sistema? -->
- **Windows:** <!-- TODO -->
- **macOS:** <!-- TODO: dispositivo virtual (ex.: BlackHole) para o áudio do sistema? -->

## Instalação

```bash
# TODO: trocar pela URL real do repositório
uv tool install git+https://github.com/<usuario>/staff-notes
```

## Uso

```bash
staff-notes record                  # grava microfone + áudio do sistema
staff-notes transcribe reuniao.wav  # gera a transcrição
```

<!-- TODO: tabela de opções de cada comando (ex.: --output-dir, --model, --format) -->

### Exemplo de saída

<!-- TODO: formato proposto, ajustar quando estiver implementado -->
```markdown
## Reunião — 2026-10-30 14:00

**[00:00:03] Você:** Bom dia, vamos começar?
**[00:00:06] Outros:** Bom dia! Pode compartilhar a tela?
```

## Tecnologias

| Tecnologia                                                   | Uso                                 |
| ------------------------------------------------------------ | ----------------------------------- |
| [Typer](https://typer.tiangolo.com/)                         | Interface de linha de comando       |
| [sounddevice](https://python-sounddevice.readthedocs.io/)    | Captura de áudio (PortAudio)        |
| [soundfile](https://python-soundfile.readthedocs.io/)        | Leitura e escrita de `.wav`         |
| [NumPy](https://numpy.org/)                                  | Manipulação dos buffers de áudio    |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper)  | Transcrição offline *(planejado)*   |

## Desenvolvimento

### Ambiente

```bash
git clone https://github.com/<usuario>/staff-notes  # TODO
cd staff-notes
uv sync
uv run staff-notes --help
```

O repositório inclui uma configuração de VSCode em `.vscode/`. Instale as
extensões recomendadas (Ruff e BasedPyright) para ter no editor as mesmas
regras do `pyproject.toml`.

### Qualidade de código

```bash
uv run ruff check .     # lint
uv run ruff format .    # formatação
uv run basedpyright     # checagem de tipos
```

### Testes

```bash
uv run pytest
```

<!-- TODO: como testar a gravação sem microfone (mock do sounddevice? fixtures .wav em tests/?) -->

### Estrutura do projeto

```
src/staff_notes/
├── cli.py            # comandos Typer
├── __main__.py       # permite `python -m staff_notes`
└── audio/
    ├── base.py       # RecorderInterface (classe base)
    ├── recorder.py   # escolhe a implementação por sistema operacional
    └── linux.py      # implementação para Linux
```

### Arquitetura

Cada sistema operacional captura o áudio do sistema de um jeito diferente, então
a gravação fica atrás de uma interface comum:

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

Mais detalhes em [docs/](docs/). <!-- TODO: docs/architecture.md com diagramas de sequência e estados -->

## Roadmap

- [ ] Gravar microfone
- [ ] Gravar áudio do sistema (Linux, Windows, macOS)
- [ ] Transcrição com faster-whisper
- [ ] Identificação de falante por trilha
- [ ] Exportar em Markdown e JSON

## Contribuindo

<!-- TODO: fluxo de branch/PR, padrão de commits (o histórico usa Conventional Commits: `feat:`, `fix:`...) -->

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
