# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false
import io
import json
import urllib.error
import urllib.request
from email.message import Message
from typing import Any

import pytest

from staff_notes.config import Settings
from staff_notes.summary.summarizer import SummaryError, summarize


def settings() -> Settings:
    return Settings(_env_file=None, llm_ai_model="m", llm_url="http://x:1/")  # pyright: ignore[reportCallIssue]


def reply(content: str) -> io.BytesIO:
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


def test_sends_the_transcript_to_the_openai_compatible_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)  # pyright: ignore[reportArgumentType]
        return reply("## Resumo\nok")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert summarize("[00:00] You: oi", settings()) == "## Resumo\nok"
    assert seen["url"] == "http://x:1/v1/chat/completions"
    assert seen["body"]["model"] == "m"
    assert seen["body"]["stream"] is False
    assert seen["body"]["messages"][-1] == {"role": "user", "content": "[00:00] You: oi"}


def test_strips_a_thinking_block(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *_a, **_k: reply("<think>hmm\nhmm</think>\n\nfinal")
    )

    assert summarize("x", settings()) == "final"


def test_reports_an_unreachable_server(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)

    with pytest.raises(SummaryError, match="Could not reach the LLM server"):
        summarize("x", settings())


def test_explains_a_request_that_exceeds_the_context(monkeypatch: pytest.MonkeyPatch) -> None:
    def too_big(*_a: object, **_k: object) -> None:
        raise urllib.error.HTTPError(
            "u",
            400,
            "bad",
            Message(),
            io.BytesIO(b"exceeds the available context size"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", too_big)

    with pytest.raises(SummaryError, match=r"HTTP 400.*exceeds.*--ctx-size"):
        summarize("x", settings())


def test_rejects_a_reply_without_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"{}"))

    with pytest.raises(SummaryError, match="empty"):
        summarize("x", settings())


def test_rejects_an_empty_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: reply("  "))

    with pytest.raises(SummaryError, match="empty"):
        summarize("x", settings())
