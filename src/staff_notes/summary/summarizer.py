# pyright: reportAny=false
# The server reply is untyped JSON; `_content` checks its shape.
import json
import re
import urllib.error
import urllib.request
from typing import cast

from staff_notes.config import Settings

PROMPT = """Você recebe a transcrição de uma reunião. Cada linha tem o formato \
"[mm:ss] Falante: texto". "You" é quem gravou (microfone); "System" são os outros \
participantes (áudio do computador).

Responda em português, em Markdown, com estas seções:
## Resumo
## Decisões
## Próximos passos
Em "Próximos passos", cite o responsável quando a transcrição disser quem é. Use apenas o que \
está na transcrição; se uma seção não tiver conteúdo, escreva "Nada identificado"."""

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _content(body: object) -> str:
    """Return the reply text of an OpenAI-style response, or ``""`` if it has another shape."""
    try:
        content = cast("object", body["choices"][0]["message"]["content"])  # pyright: ignore[reportIndexIssue]
    except (KeyError, IndexError, TypeError):
        return ""
    return content if isinstance(content, str) else ""


class SummaryError(RuntimeError):
    """The local LLM could not produce a summary (server down, model missing, bad reply)."""


def summarize(transcript: str, settings: Settings | None = None, *, timeout: float = 900) -> str:
    """Summarize a transcript with a local server that speaks the OpenAI chat API.

    Works with ``ramalama serve``, ``llama-server`` (llama.cpp), Ollama and similar. The context
    size is a server option (e.g. ``--ctx-size``), not a request parameter.

    Args:
        transcript (str): Text produced by ``format_transcript``.
        settings (Settings | None, optional): ``None`` uses the cached settings. Defaults to None.
        timeout (float, optional): Seconds to wait for the reply. Defaults to 900.

    Raises:
        SummaryError: If the server is unreachable, rejects the request or the reply is empty.

    Returns:
        str: The summary, in Markdown.
    """
    s = settings or Settings.get_settings()
    # shortcut: the whole transcript goes in one request, so it must fit the server's context
    # (--ctx-size); upgrade to chunked (map-reduce) summaries for very long meetings.
    payload = {
        "model": s.llm_ai_model,
        "stream": False,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": transcript},
        ],
    }
    request = urllib.request.Request(  # noqa: S310 - the URL is the user's own setting
        f"{s.llm_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        hint = (
            " The transcript may not fit the server context; raise --ctx-size."
            if exc.code == 400
            else ""
        )
        raise SummaryError(f"The LLM server returned HTTP {exc.code}: {detail}{hint}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SummaryError(
            f"Could not reach the LLM server at {s.llm_url}. Is it running (e.g. ramalama serve)?"
        ) from exc

    text = _THINK.sub("", _content(body)).strip()
    if not text:
        raise SummaryError("The LLM server returned an empty summary.")
    return text
