"""Tests for Gemini (default) and llama.cpp LLM providers, centralized config, retries, and usage tracking."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors as genai_errors

from jobscrapper.config import DEFAULT_GEMINI_MODEL, load_config
from jobscrapper.llm import SPEND, make_client, structured
from jobscrapper.llm_provider import (
    GeminiProvider,
    LlamaCppProvider,
    LLMAuthError,
    LLMRateLimitError,
    TokenUsage,
    UsageTracker,
    create_provider,
)


class _FakeGeminiModels:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def get(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _fake_gemini_client(*responses: Any) -> tuple[Any, _FakeGeminiModels]:
    models = _FakeGeminiModels(list(responses))
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return client, models


def _gemini_response(text: str = "", *, function_calls: list[tuple[str, dict[str, Any]]] = (), prompt_tokens: int = 10, completion_tokens: int = 5) -> Any:
    parts = []
    if text:
        parts.append(SimpleNamespace(text=text, function_call=None))
    for name, args in function_calls:
        parts.append(SimpleNamespace(text=None, function_call=SimpleNamespace(name=name, args=args)))
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=completion_tokens,
            cached_content_token_count=0,
            total_token_count=prompt_tokens + completion_tokens,
        ),
    )


def test_gemini_is_default_provider_and_env_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=AIzaTestEnvKey123456\nGEMINI_MODEL=gemini-2.5-pro\n", encoding="utf-8")

    try:
        cfg = load_config(tmp_path)
        assert cfg.active_provider() == "gemini"
        settings = cfg.llm_settings()
        assert settings.provider == "gemini"
        assert settings.model == "gemini-2.5-pro"
        assert settings.api_key == "AIzaTestEnvKey123456"
        client = make_client(cfg)
        assert isinstance(client, GeminiProvider)
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GEMINI_MODEL", None)


def test_gemini_structured_output_and_token_tracking() -> None:
    client, models = _fake_gemini_client(_gemini_response('{"ok": true, "score": 92}', prompt_tokens=120, completion_tokens=30))
    tracker = UsageTracker()
    provider = GeminiProvider(api_key="AIzaTest", default_model=DEFAULT_GEMINI_MODEL, client=client, tracker=tracker)

    parsed, resp = asyncio.run(
        provider.generate_structured(
            model=DEFAULT_GEMINI_MODEL,
            system="You evaluate.",
            prompt="Check this.",
            schema_name="eval",
            schema={"type": "object", "additionalProperties": False, "properties": {"ok": {"type": "boolean"}, "score": {"type": "integer"}}, "required": ["ok", "score"]},
        )
    )
    assert parsed == {"ok": True, "score": 92}
    assert resp.usage == TokenUsage(prompt_tokens=120, completion_tokens=30, cached_tokens=0, total_tokens=150)
    assert tracker.tokens_by_model[DEFAULT_GEMINI_MODEL].total_tokens == 150
    cfg = models.calls[0]["config"]
    assert cfg.response_mime_type == "application/json"
    assert "additionalProperties" not in json.dumps(cfg.response_json_schema)


def test_gemini_retries_rate_limits_and_surfaces_auth_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("jobscrapper.llm_provider.asyncio.sleep", _fast_sleep)
    rate_err = genai_errors.ClientError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}}, None)
    client, models = _fake_gemini_client(rate_err, _gemini_response("recovered"))
    provider = GeminiProvider(api_key="AIzaTest", client=client, max_retries=2)

    resp = asyncio.run(provider.generate_text(model="gemini-2.5-flash", system="sys", prompt="hi"))
    assert resp.text == "recovered"
    assert len(models.calls) == 2

    auth_err = genai_errors.ClientError(401, {"error": {"message": "API key not valid"}}, None)
    bad_client, _ = _fake_gemini_client(auth_err)
    bad_provider = GeminiProvider(api_key="bad", client=bad_client, max_retries=2)
    with pytest.raises(LLMAuthError):
        asyncio.run(bad_provider.generate_text(model="gemini-2.5-flash", system="sys", prompt="hi"))


def test_gemini_health_check_connectivity() -> None:
    ok_client, _ = _fake_gemini_client(SimpleNamespace(name="models/gemini-2.5-flash"))
    assert asyncio.run(GeminiProvider(api_key="AIzaTest", client=ok_client).health_check()) is True

    bad_client, _ = _fake_gemini_client(genai_errors.ClientError(401, {"error": {"message": "API_KEY_INVALID"}}, None))
    assert asyncio.run(GeminiProvider(api_key="bad", client=bad_client).health_check()) is False


def test_gemini_tool_calling_and_llm_structured_bridge() -> None:
    client, models = _fake_gemini_client(
        _gemini_response(function_calls=[("finish_form", {"status": "ready", "submit_selector": "#go"})]),
        _gemini_response('{"answer": "ok"}'),
    )
    provider = GeminiProvider(api_key="AIzaTest", client=client)

    resp = asyncio.run(
        provider.chat_with_tools(
            model="gemini-2.5-flash",
            messages=[
                {"role": "system", "content": "Fill form"},
                {"role": "user", "content": "Start"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "browser_snapshot", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "<form></form>"},
            ],
            tools=[{"type": "function", "function": {"name": "finish_form", "description": "Finish", "parameters": {"type": "object", "properties": {"status": {"type": "string"}}}}}],
        )
    )
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "finish_form"
    assert resp.tool_calls[0].arguments["submit_selector"] == "#go"
    assert len(models.calls[0]["contents"]) == 3

    before = SPEND.tokens.get("gemini-2.5-flash", (0, 0))
    out = asyncio.run(structured(provider, "gemini-2.5-flash", "sys", "usr", "test", {"type": "object", "properties": {"answer": {"type": "string"}}}))
    assert out == {"answer": "ok"}
    after = SPEND.tokens["gemini-2.5-flash"]
    assert after[0] > before[0]


def test_llamacpp_provider_structured_and_health_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "local-model"}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"status": "ok"}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
            },
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LlamaCppProvider(base_url="http://127.0.0.1:8080/v1", default_model="local-model", http_client=http)
    assert asyncio.run(provider.health_check()) is True
    data, resp = asyncio.run(
        provider.generate_structured(model="local-model", system="sys", prompt="hi", schema_name="ping", schema={"type": "object"})
    )
    assert data == {"status": "ok"}
    assert resp.usage.total_tokens == 16

    monkeypatch.setenv("LLM_PROVIDER", "llamacpp")
    cfg = load_config(tmp_path)
    assert cfg.needs_api_key() is False
    assert isinstance(create_provider(cfg.llm_settings()), LlamaCppProvider)
    asyncio.run(http.aclose())


def test_gemini_rate_limit_exhaustion_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fast_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("jobscrapper.llm_provider.asyncio.sleep", _fast_sleep)
    rate_err = genai_errors.ClientError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}}, None)
    client, _ = _fake_gemini_client(rate_err, rate_err)
    provider = GeminiProvider(api_key="AIzaTest", client=client, max_retries=1)
    with pytest.raises(LLMRateLimitError):
        asyncio.run(provider.generate_text(model="gemini-2.5-flash", system="s", prompt="p"))


def test_gemini_provider_uses_v1beta_api_version() -> None:
    provider = GeminiProvider(api_key="AIzaTest")
    assert provider._client._api_client._http_options.api_version == "v1beta"


def test_llamacpp_parses_inline_json_and_qwen_tool_calls() -> None:
    responses = [
        {"choices": [{"message": {"content": '{"name": "browser_snapshot", "arguments": {}}'}}]},
        {"choices": [{"message": {"content": '<tool_call>\n{"name": "finish_form", "arguments": {"status": "ready", "submit_selector": "#go"}}\n</tool_call>'}}]},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses.pop(0))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LlamaCppProvider(http_client=http)
    tools = [
        {"type": "function", "function": {"name": "browser_snapshot", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "finish_form", "parameters": {"type": "object", "properties": {}}}},
    ]
    r1 = asyncio.run(provider.chat_with_tools(model="qwen2.5-coder:7b", messages=[{"role": "user", "content": "hi"}], tools=tools))
    assert len(r1.tool_calls) == 1 and r1.tool_calls[0].name == "browser_snapshot"
    r2 = asyncio.run(provider.chat_with_tools(model="qwen2.5-coder:7b", messages=[{"role": "user", "content": "hi"}], tools=tools))
    assert len(r2.tool_calls) == 1 and r2.tool_calls[0].name == "finish_form" and r2.tool_calls[0].arguments["submit_selector"] == "#go"
    asyncio.run(http.aclose())
