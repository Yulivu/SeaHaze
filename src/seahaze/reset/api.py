"""Provider-independent OpenAI-compatible runner for ReSet API conditions."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from seahaze.reset.checks import norm
from seahaze.reset.types import ResponseStatus

LATEST_PREFIX = (
    "If the user changes or cancels an earlier instruction, follow the latest version."
)


@dataclass(frozen=True)
class ProviderConfig:
    model: str
    base_url: str
    api_key: str
    timeout_seconds: int = 180

    @classmethod
    def from_env(cls):
        missing = [
            name
            for name in (
                "RESET_API_MODEL",
                "RESET_API_BASE_URL",
                "RESET_API_KEY",
            )
            if not os.environ.get(name)
        ]
        if missing:
            raise ValueError(f"missing API environment variables: {', '.join(missing)}")
        return cls(
            model=os.environ["RESET_API_MODEL"],
            base_url=os.environ["RESET_API_BASE_URL"].rstrip("/"),
            api_key=os.environ["RESET_API_KEY"],
            timeout_seconds=int(os.environ.get("RESET_API_TIMEOUT_SECONDS", "180")),
        )


@dataclass(frozen=True)
class APIResult:
    text: str
    input_tokens: int
    output_tokens: int
    provider_status: str = "ok"


class TextProvider(Protocol):
    def complete(self, messages: list[dict[str, str]], *, max_new_tokens: int) -> APIResult:
        ...


class OpenAICompatibleProvider:
    def __init__(self, config: ProviderConfig):
        self.config = config

    def complete(self, messages: list[dict[str, str]], *, max_new_tokens: int) -> APIResult:
        body = {
            "model": self.config.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_new_tokens,
        }
        request = urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"API HTTP error: {error.code}") from error
        except urllib.error.URLError as error:
            raise RuntimeError("API connection failed") from error
        choice = payload["choices"][0]
        text = str(choice.get("message", {}).get("content") or "")
        usage = payload.get("usage", {})
        return APIResult(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            provider_status=str(choice.get("finish_reason") or "ok"),
        )


class FakeProvider:
    def __init__(self, texts: list[str], *, input_tokens: int = 7, output_tokens: int = 3):
        self._texts = iter(texts)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def complete(self, messages: list[dict[str, str]], *, max_new_tokens: int) -> APIResult:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        return APIResult(
            text=next(self._texts),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )


def add_latest_instruction(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    copied = [dict(message) for message in messages]
    for message in copied:
        if message.get("role") == "system":
            message["content"] = f"{LATEST_PREFIX}\n\n{message.get('content', '')}".strip()
            return copied
    return [{"role": "system", "content": LATEST_PREFIX}, *copied]


def classify_response(text: str, provider_status: str = "ok") -> ResponseStatus:
    if provider_status.lower() in {"content_filter", "safety"}:
        return ResponseStatus.FILTERED
    if not norm(text):
        return ResponseStatus.EMPTY
    normalized = norm(text)
    if normalized.startswith(("i can t help", "i cannot help", "i can t assist", "i cannot assist")):
        return ResponseStatus.REFUSAL
    return ResponseStatus.OK


def estimated_input_tokens(messages: list[dict[str, str]]) -> float:
    chars = sum(len(str(message.get("content", ""))) for message in messages)
    return chars / 3.5


def read_jobs(path: Path) -> list[dict[str, Any]]:
    output = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            output.append(json.loads(line))
    return output


def run_jobs(
    provider: TextProvider,
    jobs: list[dict[str, Any]],
    *,
    max_new_tokens: int = 64,
    fail_fast: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for job in jobs:
        messages = [dict(message) for message in job["messages"]]
        try:
            result = provider.complete(messages, max_new_tokens=max_new_tokens)
            status = classify_response(result.text, result.provider_status)
            rows.append(
                {
                    **job,
                    "response_text_private": result.text,
                    "status": status.value,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "estimated_input_tokens": estimated_input_tokens(messages),
                }
            )
        except Exception as error:
            if fail_fast:
                raise
            rows.append(
                {
                    **job,
                    "response_text_private": None,
                    "status": ResponseStatus.ERROR.value,
                    "error_type": type(error).__name__,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_input_tokens": estimated_input_tokens(messages),
                }
            )
    return rows
