[🇺🇸 English](README.md) | 🇧🇷 Português

# Staff Notes

![Python](https://img.shields.io/badge/python-3.12+-blue)
![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)
![Status](https://img.shields.io/badge/status-em%20desenvolvimento-orange)

Staff Notes é uma ferramenta de linha de comando que grava suas reuniões, transcreve
e (opcionalmente) resume, de forma 100% local: Whisper para a transcrição e um
servidor de LLM local para o resumo.

<!-- TODO: um GIF ou print do terminal gravando/transcrevendo vale mais que este parágrafo -->

## Principais recursos
- Captura microfone e áudio do sistema em trilhas separadas
- Transcrição offline com faster-whisper (GPU ou CPU), com bom suporte a português
- Identificação básica de quem falou: `You` (trilha do microfone) vs. `System` (demais participantes)
- Transcrição com timestamps, juntando as duas trilhas em uma única linha do tempo
- Resumo opcional (resumo, decisões e próximos passos) feito por um servidor de LLM local
- Privacidade: nenhum áudio ou texto sai da sua máquina

## Status do projeto

Em desenvolvimento inicial — a interface da CLI ainda pode mudar.

| Recurso                  | Linux | Windows | macOS |
| ------------------------ | :---: | :-----: | :---: |
| Gravação do microfone    |  ✅   |   🚧    |  🚧   |
| Gravação do áudio do SO  |  🚧   |   🚧    |  🚧   |
| Transcrição              |  ✅   |   🚧    |  🚧   |
| Resumo (LLM local)       |  🚧   |   🚧    |  🚧   |

✅ funciona · 🚧 em andamento · ❌ não suportado

Observações:
- A transcrição depende só do faster-whisper, então deve funcionar em outros sistemas, mas foi
  testada apenas no Linux (no macOS não há CUDA: use `LOCAL_AI_DEVICE=cpu`).
- A captura do áudio do sistema no Linux está implementada e coberta por testes unitários,
  mas ainda não foi verificada de ponta a ponta com áudio real.
- O resumo está implementado e testado com fakes, mas ainda não foi experimentado com um
  servidor de LLM real.

## Como funciona

```mermaid
flowchart LR
    Mic[Microfone] --> Rec[Recorder]
    Sys[Áudio do sistema] --> Rec
    Rec --> WAV[(2 faixas .wav)]
    WAV --> Whisper[faster-whisper]
    Whisper --> Merge[Junta por tempo<br/>You / System]
    Merge --> Txt[Transcrição .txt]
    Txt -.-> LLM[Servidor de LLM local<br/>API compatível com OpenAI]
    LLM -.-> Sum[Resumo .md]
```

Tudo acontece na sua máquina: o áudio é gravado em arquivos `.wav` locais, o
modelo Whisper roda offline e o resumo é pedido a um servidor em `localhost`.

## Requisitos

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- **Linux:** PortAudio (`sudo dnf install portaudio` ou `sudo apt install libportaudio2`).
  O áudio do sistema é capturado do monitor PulseAudio/PipeWire da saída padrão.
  <!-- TODO: confirmar os requisitos de PipeWire/PulseAudio -->
- **Windows:** <!-- TODO -->
- **macOS:** <!-- TODO: dispositivo virtual (ex.: BlackHole) para o áudio do sistema? -->
- **GPU (opcional):** uma GPU NVIDIA com driver recente, mais o extra `gpu` (veja
  [Instalação](#instalação)). O extra instala as bibliotecas CUDA (cuBLAS e cuDNN) dentro
  do ambiente virtual, então não precisa do CUDA toolkit. Sem GPU, use
  `LOCAL_AI_DEVICE=cpu` (veja [Configuração](#configuração)).
- **Resumo (opcional):** um servidor local que fale a API de chat da OpenAI, como o
  [ramalama](https://github.com/containers/ramalama), o `llama-server` do llama.cpp ou o Ollama.

## Instalação

```bash
uv tool install git+https://github.com/pedroteixeira01/staff-notes
# com GPU NVIDIA (instala as bibliotecas CUDA):
uv tool install "staff-notes[gpu] @ git+https://github.com/pedroteixeira01/staff-notes"
```

O modelo Whisper é baixado na primeira transcrição (`large-v3-turbo` por padrão).

## Uso

```bash
staff-notes record                       # grava microfone + áudio do sistema até Ctrl+C
staff-notes transcribe mic.wav sys.wav   # transcreve as duas trilhas em uma linha do tempo
staff-notes summarize transcricao.txt    # resume uma transcrição com a LLM local
staff-notes run --summary                # grava, transcreve e resume de uma vez
```

| Comando      | Opções                                                                            |
| ------------ | --------------------------------------------------------------------------------- |
| `record`     | `--duration SEGUNDOS` (padrão: até Ctrl+C)                                        |
| `transcribe` | `MIC SYS` (arquivos WAV), `-o/--output ARQUIVO`, `--language` (padrão `pt`)       |
| `summarize`  | `TRANSCRICAO` (arquivo de texto), `-o/--output ARQUIVO`                           |
| `run`        | `--duration`, `-o/--output`, `--language`, `--summary`                            |

As gravações se chamam `host_record_<data-hora>.wav` (microfone) e
`sys_record_<data-hora>.wav` (áudio do sistema) e ficam em `RECORD_OUTPUT_PATH`
(a pasta atual por padrão). Sem `-o`, a transcrição é exibida na tela, a menos que
`TRANSCRIPT_OUTPUT_PATH` esteja definido; o mesmo vale para `SUMMARIZE_OUTPUT_PATH` e o resumo.

### Exemplo de saída

Transcrição:

```text
[00:03] You: Bom dia, vamos começar?
[00:06] System: Bom dia! Pode compartilhar a tela?
```

Resumo (Markdown):

```markdown
## Resumo
...
## Decisões
...
## Próximos passos
...
```

### Servidor do resumo

O resumo é pedido a `LLM_URL` (padrão `http://localhost:8080`), no endpoint
`/v1/chat/completions`. Um modelo pequeno basta: por exemplo o
Qwen3-4B-Instruct-2507 (`Q5_K_M`, cerca de 3 GB), servido com o ramalama:

```bash
ramalama serve --port 8080 --ctx-size 16384 \
  hf://unsloth/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q5_K_M.gguf
```

A transcrição inteira vai em uma única requisição, então precisa caber no contexto do
servidor (`--ctx-size`). Se não couber, o servidor responde com erro e o comando sugere
aumentá-lo. Dividir reuniões muito longas em partes ainda não está implementado.

## Configuração

As configurações vêm de variáveis de ambiente ou do arquivo `~/.config/staff-notes/.env`.

| Variável                   | Padrão                          | Descrição                                            |
| -------------------------- | ------------------------------- | ---------------------------------------------------- |
| `FREQUENCY`                | `16000`                         | Taxa de amostragem (Hz) das gravações                |
| `BLOCK_SIZE`               | `1024`                          | Quadros lidos por iteração                           |
| `MIC_DEVICE`               | padrão do sistema               | Índice ou nome do microfone (`python -m sounddevice` lista) |
| `RECORD_OUTPUT_PATH`       | `.`                             | Pasta dos arquivos `.wav`                            |
| `LOCAL_AI_DEVICE`          | `cuda`                          | `cuda` ou `cpu`                                      |
| `LOCAL_MODEL_SIZE`         | `large-v3-turbo`                | `tiny`, `base`, `small`, `medium`, `large-v3-turbo`, `large-v3` |
| `LOCAL_MODEL_COMPUTE_TYPE` | `int8_float16`                  | Use `int8` na CPU                                    |
| `TRANSCRIPT_OUTPUT_PATH`   | não definido (exibe)            | Pasta das transcrições                               |
| `SUMMARIZE_OUTPUT_PATH`    | não definido (exibe)            | Pasta dos resumos                                    |
| `LLM_URL`                  | `http://localhost:8080`         | Servidor de LLM local                                |
| `LLM_AI_MODEL`             | `Qwen3-4B-Instruct-2507-Q5_K_M` | Nome do modelo enviado ao servidor                   |

Para rodar na CPU:

```bash
# ~/.config/staff-notes/.env
LOCAL_AI_DEVICE=cpu
LOCAL_MODEL_COMPUTE_TYPE=int8
```

## Tecnologias

| Tecnologia                                                   | Uso                                         |
| ------------------------------------------------------------ | ------------------------------------------- |
| [Typer](https://typer.tiangolo.com/)                         | Interface de linha de comando               |
| [sounddevice](https://python-sounddevice.readthedocs.io/)    | Captura do microfone (PortAudio)            |
| [SoundCard](https://github.com/bastibe/SoundCard)            | Captura do áudio do sistema no Linux (loopback) |
| [soundfile](https://python-soundfile.readthedocs.io/)        | Leitura e escrita de `.wav`                 |
| [NumPy](https://numpy.org/)                                  | Manipulação dos buffers de áudio            |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper)  | Transcrição offline                         |
| [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | Configuração           |

## Desenvolvimento

### Ambiente

```bash
git clone https://github.com/pedroteixeira01/staff-notes
cd staff-notes
uv sync                  # acrescente --extra gpu se tiver uma GPU NVIDIA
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
uv run mutmut run       # testes de mutação (áudio, transcrição, resumo e configurações)
```

Nenhum teste precisa de microfone, GPU ou modelo: `sounddevice`, `soundcard` e o
modelo Whisper são trocados por fakes (veja `tests/conftest.py`), alimentados com os
`.wav` pequenos de `tests/fixtures/` (para regenerá-los, use `tests/fixtures/make_fixtures.py`).

### Estrutura do projeto

```
src/staff_notes/
├── __main__.py         # permite `python -m staff_notes`
├── cli.py              # comandos Typer: record, transcribe, summarize, run
├── config.py           # Settings (pydantic-settings)
├── audio/
│   ├── base.py         # RecorderInterface (classe base)
│   ├── recorder.py     # escolhe a implementação por sistema operacional
│   └── linux.py        # implementação para Linux
├── transcription/
│   └── transcript.py   # Transcriber (faster-whisper) e formatação da transcrição
└── summary/
    └── summarizer.py   # resumo por um servidor compatível com a API da OpenAI
```

### Arquitetura

Cada sistema operacional captura o áudio do sistema de um jeito diferente, então
a gravação fica atrás de uma interface comum:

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

`WindowsRecorder` e `MacRecorder` ainda não estão implementados.

Mais detalhes em [docs/](docs/). <!-- TODO: docs/architecture.md com diagramas de sequência e estados -->

## Roadmap

- [x] Gravar microfone
- [x] Gravar áudio do sistema no Linux
- [ ] Gravar áudio do sistema no Windows e macOS
- [x] Transcrição com faster-whisper (GPU e CPU)
- [x] Identificação de falante por trilha (`You` / `System`)
- [x] Resumo com LLM local (a validar com um servidor real)
- [ ] Resumo de reuniões muito longas (dividir em partes)
- [ ] Exportar em Markdown e JSON
- [x] Extra opcional `gpu`, para não instalar as bibliotecas CUDA em máquinas sem GPU

## Contribuindo

<!-- TODO: fluxo de branch/PR, padrão de commits (o histórico usa Conventional Commits: `feat:`, `fix:`...) -->

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
