"""Tests for bankcat.llm.

Offline tests run everywhere. Tests marked `llm` call the real server (no mocks) and spend
tokens, so they are skipped by default and on CI. Run them yourself with: uv run pytest -m llm
They need BANKCAT_LLM_API_TOKEN set. Optional: BANKCAT_LLM_BASE_URL, BANKCAT_LLM_MODEL.
"""

import os
from collections.abc import Iterator

import httpx
import pytest
import respx

from bankcat.llm import (
    LlmApi,
    LlmHttpError,
    LlmResponseError,
    LlmUnavailableError,
)

URL = "http://llm.test"
CHAT = f"{URL}/v1/chat/completions"
OK_CHAT = {
    "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9},
}

# ---------------------------------------------------------------- offline: settings


def test_token_and_url_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BANKCAT_LLM_API_TOKEN", "from-env")
    monkeypatch.setenv("BANKCAT_LLM_BASE_URL", "http://example.test:9")
    api = LlmApi()
    assert (api.base_url, api.token) == ("http://example.test:9", "from-env")


def test_arguments_override_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BANKCAT_LLM_API_TOKEN", "from-env")
    api = LlmApi(base_url="http://other.test", token="explicit")  # noqa: S106
    assert (api.base_url, api.token) == ("http://other.test", "explicit")


def test_missing_token_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BANKCAT_LLM_API_TOKEN", raising=False)
    with pytest.raises(KeyError, match="BANKCAT_LLM_API_TOKEN"):
        LlmApi()


# ---------------------------------------------------------------- offline: HTTP layer


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[LlmApi]:
    monkeypatch.setattr(LlmApi, "retry_initial_wait", 0)
    with LlmApi(base_url=URL, token="secret", model="m") as client:  # noqa: S106
        yield client


@respx.mock
def test_chat_reuses_one_client_and_sends_auth(api: LlmApi) -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=OK_CHAT))
    first = api.chat({"model": "m", "messages": []})
    client = api.client
    api.chat({"model": "m", "messages": []})

    assert api.client is client
    assert first.content == "hi"
    assert (first.prompt_tokens, first.completion_tokens, first.finish_reason) == (7, 2, "stop")
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer secret"
    assert b'"stream":false' in request.content


def test_timeouts_are_set_once_on_the_client() -> None:
    api = LlmApi(base_url=URL, token="x", connect_timeout=2, read_timeout=90)  # noqa: S106
    assert (api.client.timeout.connect, api.client.timeout.read) == (2, 90)
    api.close()
    assert api._client is None


@respx.mock
def test_retries_5xx_then_succeeds(api: LlmApi) -> None:
    route = respx.post(CHAT).mock(
        side_effect=[httpx.Response(503, json={"error": "busy"}), httpx.Response(200, json=OK_CHAT)]
    )
    assert api.chat({}).content == "hi"
    assert route.call_count == 2


@respx.mock
def test_4xx_fails_at_once_with_the_server_message(api: LlmApi) -> None:
    route = respx.post(CHAT).mock(
        return_value=httpx.Response(400, json={"error": {"message": "Model not found"}})
    )
    with pytest.raises(LlmHttpError, match="HTTP 400: Model not found") as info:
        api.chat({})
    assert info.value.status == 400
    assert route.call_count == 1


@respx.mock
def test_connection_refused_is_retried_then_reported(api: LlmApi) -> None:
    route = respx.post(CHAT).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(LlmUnavailableError, match="lms server start"):
        api.chat({})
    assert route.call_count == LlmApi.max_attempts


@respx.mock
def test_timeout_is_reported(api: LlmApi) -> None:
    respx.post(CHAT).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(LlmUnavailableError, match="did not answer within 300s"):
        api.chat({})


@respx.mock
@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(200, text="<html>proxy</html>"), "not JSON"),
        (httpx.Response(200, json={"choices": []}), "no choices"),
        (httpx.Response(200, json={"choices": "nope"}), "Unexpected reply shape"),
    ],
)
def test_malformed_chat_replies(api: LlmApi, response: httpx.Response, message: str) -> None:
    respx.post(CHAT).mock(return_value=response)
    with pytest.raises(LlmResponseError, match=message):
        api.chat({})


@respx.mock
def test_probe_needs_usage(api: LlmApi) -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json={"choices": []}))
    with pytest.raises(LlmResponseError, match="token usage"):
        api.probe_request({"model": "m"})
    assert b'"max_tokens":1' in route.calls.last.request.content


@respx.mock
def test_get_models_validates_the_list(api: LlmApi) -> None:
    model = {"type": "llm", "publisher": "qwen", "display_name": "Qwen", "max_context_length": 8}
    respx.get(f"{URL}/api/v1/models").mock(
        return_value=httpx.Response(200, json={"models": [model, {"type": "broken"}]})
    )
    with pytest.raises(LlmResponseError, match="Unexpected model list"):
        api.get_models()
    respx.get(f"{URL}/api/v1/models").mock(
        return_value=httpx.Response(200, json={"models": [model]})
    )
    assert [m.display_name for m in api.get_models()] == ["Qwen"]


# ------------------------------------------------------- live: real server, no mocks


@pytest.mark.llm
def test_get_models() -> None:
    assert len(LlmApi().get_models()) > 0


@pytest.mark.llm
def test_probe_request() -> None:
    model = os.environ.get("BANKCAT_LLM_MODEL", "qwen/qwen3.5-9b")
    body = {"model": model, "messages": [{"role": "user", "content": "hello"}]}
    assert LlmApi().probe_request(body) > 0
