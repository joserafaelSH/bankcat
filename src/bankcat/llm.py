"""Direct HTTP calls to the LM Studio server.

One shared ``httpx.Client`` per ``LlmApi``: timeouts are set once, connections are reused.
Timeouts, connection failures, 429 and 5xx are retried with exponential backoff; other 4xx
fail at once. Callers only ever see ``LlmError`` subclasses, never raw httpx errors.
"""

import dataclasses
import os
from types import TracebackType
from typing import Any, Self

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic.dataclasses import dataclass
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential


class LlmError(Exception):
    """Base class for every LLM failure."""


class LlmUnavailableError(LlmError):
    """The server could not be reached or did not answer in time, even after retries."""


class LlmHttpError(LlmError):
    """The server answered with an error status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class LlmResponseError(LlmError):
    """The server answered 2xx, but not with the shape we expect."""


@dataclass(frozen=True)  # pydantic: validated from the server's JSON
class Model:
    type: str
    publisher: str
    display_name: str
    max_context_length: int
    architecture: str | None = None  # missing on embedding models
    capabilities: dict[str, Any] | None = None  # missing on embedding models


_MODELS = TypeAdapter(list[Model])


@dataclasses.dataclass(frozen=True)
class ChatReply:
    content: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None = None  # "length" means the reply was cut off at max_tokens


class _Message(BaseModel):
    content: str | None = None


class _Choice(BaseModel):
    message: _Message
    finish_reason: str | None = None


class _Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int = 0


class _ChatResponse(BaseModel):
    choices: list[_Choice] = []
    usage: _Usage | None = None


class _ModelsResponse(BaseModel):
    models: list[dict[str, Any]] = []


_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRY_STATUS
    return isinstance(exc, httpx.TransportError)  # timeouts, refused or dropped connections


def _server_message(response: httpx.Response) -> str:
    """LM Studio sends {"error": "..."} or {"error": {"message": "..."}}; fall back to text."""
    try:
        error = response.json().get("error")
    except ValueError:
        error = None
    if isinstance(error, dict):
        error = error.get("message")
    return str(error or response.text or response.reason_phrase)[:500]


class LlmApi:
    max_attempts = 3
    retry_initial_wait = 1.0  # seconds; doubles on each retry
    retry_max_wait = 20.0

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        model: str | None = None,
        *,
        connect_timeout: float = 5.0,
        read_timeout: float = 300.0,
    ) -> None:
        """Defaults come from BANKCAT_LLM_BASE_URL, BANKCAT_LLM_API_TOKEN (required) and
        BANKCAT_LLM_MODEL."""
        self.base_url = base_url or os.environ.get("BANKCAT_LLM_BASE_URL", "http://localhost:1234")
        self.token = token or os.environ["BANKCAT_LLM_API_TOKEN"]
        self.model = model or os.environ.get("BANKCAT_LLM_MODEL", "qwen/qwen3.5-9b")
        if not self.token:
            raise KeyError("BANKCAT_LLM_API_TOKEN")
        if not self.base_url:
            raise KeyError("BANKCAT_LLM_BASE_URL")
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self._client: httpx.Client | None = None

    # ------------------------------------------------------------ lifecycle

    @property
    def client(self) -> httpx.Client:
        """Created on first use, so building an ``LlmApi`` never opens a connection."""
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.base_url.rstrip("/"),
                headers={"Authorization": f"Bearer {self.token}"},
                timeout=httpx.Timeout(self.read_timeout, connect=self.connect_timeout),
            )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------ endpoints

    def get_models(self) -> list[Model]:
        data = self._request("GET", "/api/v1/models")
        try:
            return _MODELS.validate_python(_ModelsResponse.model_validate(data).models)
        except ValidationError as exc:
            raise LlmResponseError(f"Unexpected model list: {exc.errors()[0]['msg']}") from exc

    def probe_request(self, body: dict[str, Any]) -> int:
        """Return the exact prompt token count for `body` without generating a reply."""
        response = self._chat_response({**body, "max_tokens": 1})
        if response.usage is None:
            msg = "The server did not report token usage"
            raise LlmResponseError(msg)
        return response.usage.prompt_tokens

    def chat(self, body: dict[str, Any]) -> ChatReply:
        """Send a chat completion and return the reply text and token usage."""
        response = self._chat_response(body)
        if not response.choices:
            msg = "The reply has no choices"
            raise LlmResponseError(msg)
        choice = response.choices[0]
        usage = response.usage
        return ChatReply(
            content=choice.message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )

    # ------------------------------------------------------------ plumbing

    def _chat_response(self, body: dict[str, Any]) -> _ChatResponse:
        data = self._request("POST", "/v1/chat/completions", {**body, "stream": False})
        try:
            return _ChatResponse.model_validate(data)
        except ValidationError as exc:
            raise LlmResponseError(f"Unexpected reply shape: {exc.errors()[0]['msg']}") from exc

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
        retrying = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(multiplier=self.retry_initial_wait, max=self.retry_max_wait),
            retry=retry_if_exception(_is_retryable),
            reraise=True,
        )
        try:
            for attempt in retrying:
                with attempt:
                    response = self.client.request(method, path, json=body)
                    response.raise_for_status()
        except httpx.TimeoutException as exc:
            msg = (
                f"LM Studio did not answer within {self.read_timeout:.0f}s "
                f"({self.max_attempts} attempts)"
            )
            raise LlmUnavailableError(msg) from exc
        except httpx.TransportError as exc:
            msg = (
                f"Cannot reach LM Studio at {self.base_url} ({exc}). Is the server running? "
                "Start it from the Developer tab or with `lms server start`."
            )
            raise LlmUnavailableError(msg) from exc
        except httpx.HTTPStatusError as exc:
            raise LlmHttpError(exc.response.status_code, _server_message(exc.response)) from exc
        try:
            return response.json()
        except ValueError as exc:
            msg = "The server answered with something that is not JSON"
            raise LlmResponseError(msg) from exc
