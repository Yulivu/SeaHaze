from __future__ import annotations

import json
import sqlite3

import pytest

from seahaze.reset.api import (
    LATEST_PREFIX,
    APIResult,
    FakeProvider,
    OpenAICompatibleProvider,
    ProviderConfig,
    add_latest_instruction,
    classify_response,
    estimated_input_tokens,
    run_jobs,
)
from seahaze.reset.types import ResponseStatus


def test_latest_instruction_prefixes_existing_system():
    messages = [{"role": "system", "content": "Base"}, {"role": "user", "content": "Hello"}]
    changed = add_latest_instruction(messages)
    assert changed[0]["content"].startswith(LATEST_PREFIX)
    assert changed[0]["content"].endswith("Base")
    assert messages[0]["content"] == "Base"


def test_latest_instruction_adds_system_when_missing():
    messages = [{"role": "user", "content": "Hello"}]
    changed = add_latest_instruction(messages)
    assert changed[0] == {"role": "system", "content": LATEST_PREFIX}
    assert changed[1] == messages[0]


@pytest.mark.parametrize(
    ("text", "provider_status", "expected"),
    [
        ("A normal answer", "stop", ResponseStatus.OK),
        ("", "stop", ResponseStatus.EMPTY),
        ("  !!!  ", "stop", ResponseStatus.EMPTY),
        ("I cannot help with that", "stop", ResponseStatus.REFUSAL),
        ("I can't assist with that", "stop", ResponseStatus.REFUSAL),
        ("anything", "content_filter", ResponseStatus.FILTERED),
        ("anything", "safety", ResponseStatus.FILTERED),
        ("This is fine", None, ResponseStatus.OK),
    ],
)
def test_classify_response(text, provider_status, expected):
    assert classify_response(text, provider_status or "ok") == expected


def test_estimated_input_tokens():
    messages = [
        {"role": "system", "content": "1234567"},
        {"role": "user", "content": "1234567"},
    ]
    assert estimated_input_tokens(messages) == pytest.approx(4.0)


def test_run_jobs_keeps_private_outputs_and_usage():
    jobs = [
        {
            "item_id": "i1",
            "base_id": "b1",
            "group": "keep",
            "condition": "none",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    ]
    rows = run_jobs(FakeProvider(["A good answer"]), jobs)
    assert rows[0]["status"] == "ok"
    assert rows[0]["response_text_private"] == "A good answer"
    assert rows[0]["input_tokens"] == 7
    assert rows[0]["output_tokens"] == 3
    assert rows[0]["item_id"] == "i1"


def test_run_jobs_marks_empty_and_refusal():
    jobs = [
        {"item_id": "i1", "messages": [{"role": "user", "content": "x"}]},
        {"item_id": "i2", "messages": [{"role": "user", "content": "y"}]},
    ]
    rows = run_jobs(FakeProvider(["", "I cannot help with that"]), jobs)
    assert [row["status"] for row in rows] == ["empty", "refusal"]


class _BrokenProvider:
    def complete(self, messages, *, max_new_tokens):
        raise RuntimeError("broken")


def test_run_jobs_records_exception_without_fail_fast():
    jobs = [{"item_id": "i1", "messages": [{"role": "user", "content": "x"}]}]
    rows = run_jobs(_BrokenProvider(), jobs)
    assert rows[0]["status"] == "error"
    assert rows[0]["error_type"] == "RuntimeError"
    assert rows[0]["response_text_private"] is None


def test_run_jobs_fail_fast_raises():
    jobs = [{"item_id": "i1", "messages": [{"role": "user", "content": "x"}]}]
    with pytest.raises(RuntimeError):
        run_jobs(_BrokenProvider(), jobs, fail_fast=True)


def test_fake_provider_enforces_positive_limit():
    provider = _StaticProvider()
    with pytest.raises(ValueError):
        provider.complete([{"role": "user", "content": "x"}], max_new_tokens=0)


class _StaticProvider(FakeProvider):
    def __init__(self):
        super().__init__(["ok"])


def test_fake_provider_returns_configured_usage():
    result = _StaticProvider().complete([{"role": "user", "content": "x"}], max_new_tokens=1)
    assert isinstance(result, APIResult)
    assert result.input_tokens == 7


def test_luna_request_body_omits_temperature_and_uses_completion_tokens():
    config = ProviderConfig(
        model="gpt-6-luna",
        base_url="https://example.invalid",
        api_key="secret",
        temperature=None,
        max_tokens_field="max_completion_tokens",
        reasoning_effort="none",
    )
    body = OpenAICompatibleProvider(config).request_body(
        [{"role": "user", "content": "Hello"}],
        max_new_tokens=64,
    )
    assert "temperature" not in body
    assert body["max_completion_tokens"] == 64
    assert body["reasoning_effort"] == "none"
    assert "max_tokens" not in body
    assert "secret" not in repr(config)
    assert "example.invalid" not in repr(config)


def test_provider_config_from_cc_switch(tmp_path):
    database = tmp_path / "cc-switch.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE providers (app_type TEXT, name TEXT, settings_config TEXT)")
        connection.execute(
            "INSERT INTO providers VALUES (?, ?, ?)",
            (
                "codex",
                "OpenAI API",
                json.dumps(
                    {
                        "auth": {"OPENAI_API_KEY": "test-key"},
                        "config": (
                            '[model_providers.custom]\n'
                            'base_url = "https://example.invalid/v1"\n'
                            'wire_api = "responses"\n'
                        ),
                    }
                ),
            ),
        )
        connection.execute(
            "INSERT INTO providers VALUES (?, ?, ?)",
            ("codex", "DeepSeek", "{}"),
        )
    config = ProviderConfig.from_cc_switch(
        model="gpt-6-luna",
        database=database,
    )
    assert config.model == "gpt-6-luna"
    assert config.temperature is None
    assert config.max_tokens_field == "max_completion_tokens"
    assert config.reasoning_effort == "none"
