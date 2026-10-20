[🇺🇸 English](README.md) | 🇧🇷 Português

# Staff Notes
Staff Notes é uma ferramenta de linha de comando que grava suas reuniões e
gera transcrições de forma 100% local, usando Whisper.

## Principais recursos
- Captura microfone e áudio do sistema em trilhas separadas
- Transcrição offline com faster-whisper, com bom suporte a português
- Identificação básica de quem falou (trilha do mic vs. demais participantes)
- Saída em Markdown/JSON, com timestamps
- Privacidade: nenhum áudio sai da sua máquina

## Uso rápido
    staff record
    staff transcribe reuniao.wav
