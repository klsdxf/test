from __future__ import annotations

import json
from dataclasses import dataclass
from http.client import HTTPException
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

Message = dict[str, Any]


def encode_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class ModelError(Exception):
    """A model failure with a message safe to show in the CLI."""


class TransientModelError(ModelError):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def as_payload(self) -> Message:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class ModelResponse:
    text: str | None = None
    calls: tuple[ToolCall, ...] = ()
    reasoning_summary: str | None = None

    def as_message(self) -> Message:
        message: Message = {"role": "assistant", "content": self.text}
        if self.calls:
            message["tool_calls"] = [call.as_payload() for call in self.calls]
        return message


class Model(Protocol):
    def complete(self, messages: list[Message], tools: list[Message]) -> ModelResponse: ...


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep credentials on the endpoint explicitly configured by the user.
        return None


class ChatCompletionsModel:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 30):
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("LLM_BASE_URL 需要是有效的 HTTP(S) API 根地址。")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.opener = build_opener(NoRedirect())

    def complete(self, messages: list[Message], tools: list[Message]) -> ModelResponse:
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto"}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, encode_json(body).encode("utf-8"), headers, method="POST")

        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = response.read(1_000_001)
        except HTTPError as error:
            status = error.code
            delay = (error.headers or {}).get("Retry-After", "").strip()
            error.close()
            if status in (429, 502, 503, 504):
                # Don't retry early if the server asks us to wait beyond our budget.
                if delay and (not delay.isascii() or not delay.isdigit() or len(delay) > 3):
                    raise ModelError(f"模型接口返回 HTTP {status}，请稍后重试。") from None
                raise TransientModelError(
                    f"模型接口返回 HTTP {status}。", int(delay) if delay else None
                ) from None
            if status in (401, 403):
                raise ModelError(f"模型接口返回 HTTP {status}，请检查鉴权配置。") from None
            raise ModelError(f"模型接口返回 HTTP {status}。") from None
        except TimeoutError:
            raise TransientModelError("模型请求超时。") from None
        except URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise TransientModelError("模型请求超时。") from None
            raise TransientModelError("无法连接模型接口。") from None
        except (OSError, HTTPException):
            raise TransientModelError("模型连接中断。") from None

        if len(data) > 1_000_000:
            raise ModelError("模型响应过大。")
        try:
            return parse_response(json.loads(data))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
            raise ModelError("模型返回了无法解析的 Chat Completions 响应。") from None


def parse_response(payload: Message) -> ModelResponse:
    choice = payload["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ModelError("模型输出已被截断。")
    message = choice["message"]
    text = message.get("content")
    if text is None:
        text = message.get("refusal")
    if text is not None and not isinstance(text, str):
        raise ValueError("Expected text content.")

    raw_calls = message.get("tool_calls")
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise ValueError("Expected a list of tool calls.")
    calls = []
    ids = set()
    for raw_call in raw_calls:
        function = raw_call["function"]
        call_id, name, arguments = raw_call["id"], function["name"], function["arguments"]
        if (
            raw_call["type"] != "function"
            or not isinstance(call_id, str)
            or not call_id
            or call_id in ids
            or not isinstance(name, str)
            or not name
            or not isinstance(arguments, str)
        ):
            raise ValueError("Invalid function call envelope.")
        ids.add(call_id)
        calls.append(ToolCall(call_id, name, arguments))

    if not calls and not (text and text.strip()):
        raise ModelError("模型没有返回有效的回答或工具调用。")
    summary = message.get("reasoning_summary")
    return ModelResponse(text, tuple(calls), summary if isinstance(summary, str) else None)
