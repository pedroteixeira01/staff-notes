# pyright: reportPrivateUsage=false, reportUnusedCallResult=false, reportAny=false
# pyright: reportUnusedParameter=false
import io
import json
import urllib.error
import urllib.request
from collections.abc import Callable
from email.message import Message
from typing import cast

import pytest

from staff_notes.config import Settings
from staff_notes.summary.summarizer import PROMPT, SummaryError, summarize


def settings() -> Settings:
    return Settings(_env_file=None, llm_ai_model="m", llm_url="http://x:1/")  # pyright: ignore[reportCallIssue]


def reply(content: str) -> io.BytesIO:
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


def urlopen_returning(raw: io.BytesIO) -> Callable[..., io.BytesIO]:
    def fake(*_args: object, **_kwargs: object) -> io.BytesIO:
        return raw

    return fake


def test_sends_the_transcript_to_the_openai_compatible_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data)  # pyright: ignore[reportArgumentType]
        return reply("## Resumo\nok")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert summarize("[00:00] You: oi", settings()) == "## Resumo\nok"
    assert seen["url"] == "http://x:1/v1/chat/completions"
    body = cast("dict[str, object]", seen["body"])
    assert body["model"] == "m"
    assert body["stream"] is False
    assert cast("list[dict[str, str]]", body["messages"])[-1] == {
        "role": "user",
        "content": "[00:00] You: oi",
    }


def test_strips_a_thinking_block(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        urllib.request, "urlopen", urlopen_returning(reply("<think>hmm\nhmm</think>\n\nfinal"))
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
    monkeypatch.setattr(urllib.request, "urlopen", urlopen_returning(io.BytesIO(b"{}")))

    with pytest.raises(SummaryError, match="empty"):
        summarize("x", settings())


def test_rejects_an_empty_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", urlopen_returning(reply("  ")))

    with pytest.raises(SummaryError, match="empty"):
        summarize("x", settings())


def capture_request(monkeypatch: pytest.MonkeyPatch, content: str = "ok") -> dict[str, object]:
    seen: dict[str, object] = {}

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        seen["request"] = request
        seen["timeout"] = timeout
        seen["body"] = json.loads(cast("bytes", request.data))
        return reply(content)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return seen


def test_request_carries_the_prompt_low_temperature_json_header_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = capture_request(monkeypatch)

    summarize("texto", settings(), timeout=12)

    body = cast("dict[str, object]", seen["body"])
    request = cast("urllib.request.Request", seen["request"])
    assert cast("list[dict[str, str]]", body["messages"])[0] == {
        "role": "system",
        "content": PROMPT,
    }
    assert body["temperature"] == 0.2
    assert request.get_header("Content-type") == "application/json"
    assert seen["timeout"] == 12


def test_default_timeout_is_fifteen_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = capture_request(monkeypatch)

    summarize("texto", settings())

    assert seen["timeout"] == 900


def test_uses_the_cached_settings_when_none_are_given(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = capture_request(monkeypatch)
    monkeypatch.setenv("LLM_URL", "http://env:9")
    monkeypatch.setenv("LLM_AI_MODEL", "from-env")

    summarize("texto")

    assert cast("urllib.request.Request", seen["request"]).full_url == (
        "http://env:9/v1/chat/completions"
    )
    assert cast("dict[str, object]", seen["body"])["model"] == "from-env"


def test_unreachable_server_message_names_the_url_and_a_server_to_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)

    with pytest.raises(SummaryError) as info:
        summarize("x", settings())

    assert str(info.value) == (
        "Could not reach the LLM server at http://x:1/. Is it running (e.g. ramalama serve)?"
    )


def test_a_timeout_is_reported_like_an_unreachable_server(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(*_a: object, **_k: object) -> None:
        raise TimeoutError

    monkeypatch.setattr(urllib.request, "urlopen", slow)

    with pytest.raises(SummaryError, match="Could not reach the LLM server"):
        summarize("x", settings())


def http_error(code: int, body: bytes) -> Callable[..., None]:
    def fail(*_a: object, **_k: object) -> None:
        raise urllib.error.HTTPError("u", code, "m", Message(), io.BytesIO(body))

    return fail


def test_context_error_message_has_the_status_the_detail_and_the_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", http_error(400, b"too long"))

    with pytest.raises(SummaryError) as info:
        summarize("x", settings())

    assert str(info.value) == (
        "The LLM server returned HTTP 400: too long"
        " The transcript may not fit the server context; raise --ctx-size."
    )


def test_other_http_errors_have_no_context_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", http_error(500, b"boom"))

    with pytest.raises(SummaryError) as info:
        summarize("x", settings())

    assert str(info.value) == "The LLM server returned HTTP 500: boom"


def test_the_error_detail_is_cut_at_300_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", http_error(500, b"a" * 400))

    with pytest.raises(SummaryError) as info:
        summarize("x", settings())

    assert str(info.value) == f"The LLM server returned HTTP 500: {'a' * 300}"


@pytest.mark.parametrize(
    "body",
    [
        "[]",
        '{"choices": []}',
        '{"choices": [{}]}',
        '{"choices": [{"message": {}}]}',
        '{"choices": [{"message": {"content": null}}]}',
        '{"choices": [{"message": {"content": 5}}]}',
        '{"choices": null}',
    ],
)
def test_replies_with_an_unexpected_shape_are_reported_as_empty(
    monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", urlopen_returning(io.BytesIO(body.encode())))

    with pytest.raises(SummaryError) as info:
        summarize("x", settings())

    assert str(info.value) == "The LLM server returned an empty summary."


def test_only_the_first_choice_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = {"choices": [{"message": {"content": "first"}}, {"message": {"content": "second"}}]}
    monkeypatch.setattr(
        urllib.request, "urlopen", urlopen_returning(io.BytesIO(json.dumps(raw).encode()))
    )

    assert summarize("x", settings()) == "first"


def test_an_error_body_that_is_not_utf8_is_still_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", http_error(500, b"bad \xff byte"))

    with pytest.raises(SummaryError) as info:
        summarize("x", settings())

    assert str(info.value) == "The LLM server returned HTTP 500: bad \ufffd byte"
