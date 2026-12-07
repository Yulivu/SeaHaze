"""Provider-independent OpenAI-compatible runner for ReSet API conditions."""

from __future__ import annotations

import json
import os
import sqlite3
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from seahaze.reset.checks import norm
from seahaze.reset.types import ResponseStatus

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 runtime
    import tomli as tomllib

LATEST_PREFIX = (
    "If the user changes or cancels an earlier instruction, follow the latest version."
)


@dataclass(frozen=True)
class ProviderConfig:
    model: str
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    timeout_seconds: int = 180
    temperature: float | None = 0
    max_tokens_field: str = "max_tokens"
    reasoning_effort: str | None = None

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
            temperature=(
                None
                if os.environ.get("RESET_API_TEMPERATURE", "0").lower() == "omit"
                else float(os.environ.get("RESET_API_TEMPERATURE", "0"))
            ),
            max_tokens_field=os.environ.get(
                "RESET_API_MAX_TOKENS_FIELD",
                "max_tokens",
            ),
            reasoning_effort=os.environ.get("RESET_API_REASONING_EFFORT") or None,
        )

    @classmethod
    def from_cc_switch(
        cls,
        *,
        model: str,
        provider_name: str = "OpenAI API",
        app_type: str = "codex",
        database: Path | None = None,
        timeout_seconds: int = 180,
    ):
        path = database or Path.home() / ".cc-switch" / "cc-switch.db"
        with sqlite3.connect(path) as connection:
            rows = connection.execute(
                "SELECT settings_config FROM providers WHERE app_type = ? AND name = ?",
                (app_type, provider_name),
            ).fetchall()
        if len(rows) != 1:
            raise ValueError(
                f"expected exactly one cc-switch provider {app_type!r}/{provider_name!r}, found {len(rows)}"
            )
        settings = json.loads(str(rows[0][0]))
        api_key = str(settings.get("auth", {}).get("OPENAI_API_KEY") or "")
        config_text = str(settings.get("config") or "")
        config = tomllib.loads(config_text)
        base_url = str(
            config.get("model_providers", {})
            .get("custom", {})
            .get("base_url")
            or ""
        ).rstrip("/")
        wire_api = str(
            config.get("model_providers", {})
            .get("custom", {})
            .get("wire_api")
            or ""
        )
        if not api_key or not base_url:
            raise ValueError("cc-switch provider is missing API key or base URL")
        if wire_api and wire_api != "responses":
            raise ValueError(f"unexpected cc-switch wire_api: {wire_api}")
        return cls(
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            temperature=None,
            max_tokens_field="max_completion_tokens",
            reasoning_effort="none",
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
        return self.complete_body(self.request_body(messages, max_new_tokens=max_new_tokens))

    def request_body(self, messages: list[dict[str, str]], *, max_new_tokens: int) -> dict[str, Any]:
        body = {
            "model": self.config.model,
            "messages": messages,
            self.config.max_tokens_field: max_new_tokens,
        }
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        if self.config.reasoning_effort is not None:
            body["reasoning_effort"] = self.config.reasoning_effort
        return body

    def complete_body(self, body: dict[str, Any]) -> APIResult:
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
