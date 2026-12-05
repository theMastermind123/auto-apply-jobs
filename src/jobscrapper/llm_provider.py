"""Provider-agnostic LLM abstraction with Gemini (default) and llama.cpp local inference support."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from jobscrapper.config import DEFAULT_GEMINI_MODEL, DEFAULT_LLAMACPP_BASE_URL, DEFAULT_LLAMACPP_MODEL, LLMSettings

logger = logging.getLogger("jobscrapper.llm")

RETRY_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_MAX_RETRIES = 4
DEFAULT_BASE_DELAY_S = 1.0
DEFAULT_MAX_DELAY_S = 30.0
DEFAULT_TIMEOUT_S = 180.0


class LLMError(Exception):
    """Base error for all LLM provider failures."""

    def __init__(self, message: str, *, status_code: int = 0, code: str = "", provider: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.provider = provider


class LLMAuthError(LLMError):
    """Authentication or invalid API key failure."""


class LLMRateLimitError(LLMError):
    """Rate limit or quota throttling from provider."""


class LLMQuotaError(LLMError):
    """Account billing/quota exhaustion."""


class LLMTransientError(LLMError):
    """Transient network, timeout, or upstream 5xx error."""


class LLMBadRequestError(LLMError):
    """Invalid request schema, model name, or payload."""


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token usage reported by an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ToolCall:
    """Normalized function/tool call emitted by a model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized response from any LLM provider."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    provider: str = ""
    request_id: str = ""
    raw: Any = None


class UsageTracker:
    """Thread/async-safe token usage aggregator per model."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.tokens_by_model: dict[str, TokenUsage] = {}

    def record(self, model: str, usage: TokenUsage) -> None:
        self.calls += 1
        prev = self.tokens_by_model.get(model, TokenUsage())
        self.tokens_by_model[model] = TokenUsage(
            prompt_tokens=prev.prompt_tokens + usage.prompt_tokens,
            completion_tokens=prev.completion_tokens + usage.completion_tokens,
            cached_tokens=prev.cached_tokens + usage.cached_tokens,
            total_tokens=prev.total_tokens + usage.total_tokens,
        )


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_json_payload(text: str, schema_name: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(text)
    if not cleaned:
        raise ValueError(f"Model returned empty output for {schema_name}")
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise TypeError(f"Model returned non-object JSON for {schema_name}")
    return parsed


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Ensure JSON schema is accepted by Gemini structured output without unsupported keywords."""
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "additionalProperties":
            continue
        if isinstance(value, dict):
            out[key] = _sanitize_gemini_schema(value)
        elif isinstance(value, list):
            out[key] = [_sanitize_gemini_schema(item) if isinstance(item, dict) else item for item in value]
        else:
            out[key] = value
    return out


async def retry_async(
    operation: Callable[[], Awaitable[Any]],
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY_S,
    max_delay: float = DEFAULT_MAX_DELAY_S,
    retryable: Callable[[BaseException], bool] | None = None,
    provider_name: str = "llm",
) -> Any:
    """Execute an async LLM call with exponential backoff and jitter for transient/rate-limit errors."""
    is_retryable = retryable or (lambda exc: isinstance(exc, (LLMRateLimitError, LLMTransientError)))
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt)) * (0.75 + random.random() * 0.5)
            logger.warning("%s call failed (%s); retrying attempt %d/%d in %.2fs", provider_name, type(exc).__name__, attempt + 1, max_retries, delay)
            await asyncio.sleep(delay)
            attempt += 1


class LLMProvider(ABC):
    """Clean interface for LLM backends (Gemini, llama.cpp, OpenAI-compatible)."""

    provider_name: str = "base"

    def __init__(self, tracker: UsageTracker | None = None) -> None:
        self.tracker = tracker or UsageTracker()

    @abstractmethod
    async def generate_text(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Generate a plain text completion."""

    @abstractmethod
    async def generate_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        parts: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Generate JSON matching `schema` and return `(parsed_dict, response)`."""

    @abstractmethod
    async def chat_with_tools(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Multi-turn chat completion supporting OpenAI-format messages and tool schemas."""

    @abstractmethod
    async def health_check(self) -> bool:
        """Verify credentials / endpoint connectivity with minimal overhead."""


class GeminiProvider(LLMProvider):
    """Google Gemini provider backed by the official `google-genai` SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        default_model: str = DEFAULT_GEMINI_MODEL,
        max_retries: int = DEFAULT_MAX_RETRIES,
        timeout: float = DEFAULT_TIMEOUT_S,
        client: genai.Client | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        super().__init__(tracker=tracker)
        if not api_key and client is None:
            raise LLMAuthError("GEMINI_API_KEY is not configured.", status_code=401, provider=self.provider_name)
        self._api_key = api_key
        self.default_model = default_model
        self.max_retries = max_retries
        self.timeout = timeout
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(api_version="v1beta"),
        )

    def _map_error(self, error: Exception) -> LLMError:
        if isinstance(error, LLMError):
            return error
        if isinstance(error, genai_errors.APIError):
            code = int(getattr(error, "code", 0) or 0)
            msg = str(error)
            logger.warning("Gemini APIError code=%s: %s", code, msg)
            if code in (401, 403) and ("key" in msg.lower() or "api_key" in msg.lower() or "permission" in msg.lower() or code == 401):
                return LLMAuthError(msg, status_code=code, provider=self.provider_name)
            if code == 429 or "resource_exhausted" in msg.lower() or "quota" in msg.lower():
                return LLMRateLimitError(msg, status_code=429, provider=self.provider_name)
            if code in (408, 500, 502, 503, 504):
                return LLMTransientError(msg, status_code=code, provider=self.provider_name)
            if 400 <= code < 500:
                return LLMBadRequestError(msg, status_code=code, provider=self.provider_name)
            return LLMTransientError(msg, status_code=code, provider=self.provider_name)
        if isinstance(error, (httpx.ConnectError, httpx.TimeoutException, TimeoutError, ConnectionError, OSError)):
            return LLMTransientError(str(error), provider=self.provider_name)
        return LLMError(str(error), provider=self.provider_name)

    @staticmethod
    def _extract_usage(response: Any) -> TokenUsage:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return TokenUsage()
        prompt = int(getattr(meta, "prompt_token_count", 0) or 0)
        completion = int(getattr(meta, "candidates_token_count", 0) or 0)
        cached = int(getattr(meta, "cached_content_token_count", 0) or 0)
        total = int(getattr(meta, "total_token_count", 0) or (prompt + completion))
        return TokenUsage(prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached, total_tokens=total)

    @staticmethod
    def _build_parts(prompt: str, parts: list[dict[str, Any]] | None = None) -> list[Any]:
        out: list[Any] = []
        if prompt:
            out.append(genai_types.Part.from_text(text=prompt))
        for item in parts or []:
            kind = item.get("type")
            if kind == "bytes":
                out.append(genai_types.Part.from_bytes(data=item["data"], mime_type=item["mime_type"]))
            elif kind == "text":
                out.append(genai_types.Part.from_text(text=item["text"]))
            elif kind == "image_url":
                url = str((item.get("image_url") or {}).get("url", ""))
                if url.startswith("data:") and ";base64," in url:
                    header, b64 = url.split(";base64,", 1)
                    mime = header.removeprefix("data:") or "image/png"
                    out.append(genai_types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))
        return out or [genai_types.Part.from_text(text="")]

    @staticmethod
    def _to_gemini_contents(messages: list[dict[str, Any]]) -> tuple[str | None, list[genai_types.Content]]:
        system_parts: list[str] = []
        contents: list[genai_types.Content] = []
        call_names: dict[str, str] = {}

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content")
            if role == "system":
                if isinstance(content, str) and content.strip():
                    system_parts.append(content)
                continue

            if role == "assistant":
                parts: list[genai_types.Part] = []
                if isinstance(content, str) and content:
                    parts.append(genai_types.Part.from_text(text=content))
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name", ""))
                    call_id = str(tc.get("id", ""))
                    if call_id and name:
                        call_names[call_id] = name
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                    except ValueError:
                        args = {}
                    parts.append(genai_types.Part.from_function_call(name=name, args=args))
                if parts:
                    contents.append(genai_types.Content(role="model", parts=parts))
                continue

            if role == "tool":
                call_id = str(msg.get("tool_call_id", ""))
                fn_name = str(msg.get("name") or call_names.get(call_id, "tool"))
                response_part = genai_types.Part.from_function_response(
                    name=fn_name,
                    response={"result": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)},
                )
                if contents and contents[-1].role == "user" and contents[-1].parts and any(p.function_response is not None for p in contents[-1].parts):
                    contents[-1].parts.append(response_part)
                else:
                    contents.append(genai_types.Content(role="user", parts=[response_part]))
                continue

            # user role
            if isinstance(content, list):
                user_parts = GeminiProvider._build_parts("", content)
                # Preserve any plain text parts in list
                text_parts = [genai_types.Part.from_text(text=item["text"]) for item in content if item.get("type") == "text" and item.get("text")]
                non_text = [p for p in user_parts if p.inline_data is not None]
                combined = [*text_parts, *non_text]
                contents.append(genai_types.Content(role="user", parts=combined or [genai_types.Part.from_text(text="")]))
            else:
                contents.append(genai_types.Content(role="user", parts=[genai_types.Part.from_text(text=str(content or ""))]))

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    @staticmethod
    def _to_gemini_tools(tools: list[dict[str, Any]] | None) -> list[genai_types.Tool] | None:
        if not tools:
            return None
        declarations: list[genai_types.FunctionDeclaration] = []
        for entry in tools:
            fn = entry.get("function") if entry.get("type") == "function" else entry
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            params = fn.get("parameters")
            declarations.append(
                genai_types.FunctionDeclaration(
                    name=str(fn["name"]),
                    description=str(fn.get("description") or fn["name"]),
                    parameters_json_schema=_sanitize_gemini_schema(params) if isinstance(params, dict) else None,
                )
            )
        return [genai_types.Tool(function_declarations=declarations)] if declarations else None

    async def _call(self, model: str, contents: Any, config: genai_types.GenerateContentConfig) -> Any:
        chosen = model or self.default_model

        async def _once() -> Any:
            try:
                return await asyncio.wait_for(
                    self._client.aio.models.generate_content(model=chosen, contents=contents, config=config),
                    timeout=self.timeout,
                )
            except Exception as exc:
                raise self._map_error(exc) from exc

        return await retry_async(_once, max_retries=self.max_retries, provider_name=self.provider_name)

    def _to_response(self, model: str, raw: Any) -> LLMResponse:
        usage = self._extract_usage(raw)
        self.tracker.record(model, usage)
        text = ""
        tool_calls: list[ToolCall] = []
        candidates = getattr(raw, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None) and getattr(candidates[0].content, "parts", None):
            text_chunks: list[str] = []
            for part in candidates[0].content.parts:
                if getattr(part, "text", None):
                    text_chunks.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    args = dict(getattr(fc, "args", None) or {})
                    tool_calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=str(fc.name), arguments=args))
            text = "\n".join(text_chunks).strip()
        elif getattr(raw, "text", None):
            text = str(raw.text)
        logger.debug("gemini model=%s prompt=%d completion=%d", model, usage.prompt_tokens, usage.completion_tokens)
        return LLMResponse(text=text, tool_calls=tool_calls, usage=usage, model=model, provider=self.provider_name, raw=raw)

    async def generate_text(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        chosen = model or self.default_model
        cfg = genai_types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=temperature,
        )
        raw = await self._call(chosen, prompt, cfg)
        return self._to_response(chosen, raw)

    async def generate_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        parts: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        chosen = model or self.default_model
        cfg = genai_types.GenerateContentConfig(
            system_instruction=system or None,
            response_mime_type="application/json",
            response_json_schema=_sanitize_gemini_schema(schema),
            temperature=temperature if temperature is not None else 0.1,
        )
        contents = self._build_parts(prompt, parts) if parts else prompt
        raw = await self._call(chosen, contents, cfg)
        resp = self._to_response(chosen, raw)
        return _parse_json_payload(resp.text, schema_name), resp

    async def chat_with_tools(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        chosen = model or self.default_model
        system_instruction, contents = self._to_gemini_contents(messages)
        cfg = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=self._to_gemini_tools(tools),
            temperature=temperature,
        )
        raw = await self._call(chosen, contents, cfg)
        return self._to_response(chosen, raw)

    async def health_check(self) -> bool:
        try:
            async def _ping() -> Any:
                return await asyncio.wait_for(self._client.aio.models.get(model=self.default_model), timeout=15.0)

            await retry_async(_ping, max_retries=0, provider_name=self.provider_name)
            return True
        except Exception as exc:  # noqa: BLE001
            mapped = self._map_error(exc)
            return not isinstance(mapped, LLMAuthError)


class LlamaCppProvider(LLMProvider):
    """Local `llama.cpp` server inference via its OpenAI-compatible HTTP endpoint."""

    provider_name = "llamacpp"

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_LLAMACPP_BASE_URL,
        default_model: str = DEFAULT_LLAMACPP_MODEL,
        api_key: str = "llamacpp-local",
        timeout: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
        tracker: UsageTracker | None = None,
    ) -> None:
        super().__init__(tracker=tracker)
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = http_client

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        async def _once() -> dict[str, Any]:
            try:
                if self._client is not None:
                    resp = await self._client.post(f"{self.base_url}{path}", json=payload, headers=headers, timeout=self.timeout)
                else:
                    async with httpx.AsyncClient(timeout=self.timeout) as client:
                        resp = await client.post(f"{self.base_url}{path}", json=payload, headers=headers)
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                raise LLMTransientError(f"Cannot reach llama.cpp server at {self.base_url}: {exc}", provider=self.provider_name) from exc
            if resp.status_code == 429:
                raise LLMRateLimitError(resp.text, status_code=429, provider=self.provider_name)
            if resp.status_code >= 500 or resp.status_code == 408:
                raise LLMTransientError(resp.text, status_code=resp.status_code, provider=self.provider_name)
            if resp.status_code in (401, 403):
                raise LLMAuthError(resp.text, status_code=resp.status_code, provider=self.provider_name)
            if resp.status_code >= 400:
                raise LLMBadRequestError(resp.text, status_code=resp.status_code, provider=self.provider_name)
            return dict(resp.json())

        return await retry_async(_once, max_retries=self.max_retries, provider_name=self.provider_name)

    @staticmethod
    def _extract_inline_tool_calls(content: str, allowed_names: set[str]) -> list[ToolCall]:
        """Fallback for local models (e.g. Qwen/llama.cpp) that emit tool JSON in `content` instead of `tool_calls`."""
        if not content.strip() or not allowed_names:
            return []
        candidates: list[str] = []
        for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL):
            candidates.append(match.group(1))
        if not candidates:
            cleaned = _strip_json_fences(content)
            if cleaned.startswith("{") and cleaned.endswith("}"):
                candidates.append(cleaned)
        parsed_calls: list[ToolCall] = []
        for raw_json in candidates:
            try:
                obj = json.loads(raw_json)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            name = str(obj.get("name") or "")
            if name not in allowed_names:
                continue
            raw_args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except ValueError:
                    raw_args = {}
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            parsed_calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=args))
        return parsed_calls

    def _parse_chat(self, model: str, data: dict[str, Any], allowed_tool_names: set[str] | None = None) -> LLMResponse:
        usage_raw = data.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
            total_tokens=int(usage_raw.get("total_tokens", 0) or 0),
        )
        self.tracker.record(model, usage)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            except ValueError:
                args = {}
            tool_calls.append(ToolCall(id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"), name=str(fn.get("name", "")), arguments=args))
        text = str(message.get("content") or "")
        if not tool_calls and allowed_tool_names:
            tool_calls = self._extract_inline_tool_calls(text, allowed_tool_names)
            if tool_calls:
                text = ""
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            usage=usage,
            model=model,
            provider=self.provider_name,
            raw=data,
        )

    async def generate_text(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        chosen = model or self.default_model
        payload: dict[str, Any] = {
            "model": chosen,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        data = await self._post("/chat/completions", payload)
        return self._parse_chat(chosen, data)

    async def generate_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        parts: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        chosen = model or self.default_model
        payload: dict[str, Any] = {
            "model": chosen,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
        }
        if temperature is not None:
            payload["temperature"] = temperature
        data = await self._post("/chat/completions", payload)
        resp = self._parse_chat(chosen, data)
        return _parse_json_payload(resp.text, schema_name), resp

    async def chat_with_tools(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        chosen = model or self.default_model
        payload: dict[str, Any] = {"model": chosen, "messages": messages}
        allowed_names: set[str] = set()
        if tools:
            payload["tools"] = tools
            for entry in tools:
                fn = entry.get("function") if entry.get("type") == "function" else entry
                if isinstance(fn, dict) and fn.get("name"):
                    allowed_names.add(str(fn["name"]))
        if temperature is not None:
            payload["temperature"] = temperature
        data = await self._post("/chat/completions", payload)
        return self._parse_chat(chosen, data, allowed_tool_names=allowed_names)

    async def health_check(self) -> bool:
        try:
            if self._client is not None:
                resp = await self._client.get(f"{self.base_url}/models", timeout=5.0)
            else:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(f"{self.base_url}/models")
            return resp.status_code == 200
        except Exception:  # noqa: BLE001
            return False


class OpenAICompatibleProvider(LLMProvider):
    """Adapter wrapping `AsyncOpenAI` (OrcaRouter or test `ScriptedModel`)."""

    provider_name = "orcarouter"

    def __init__(self, client: Any, *, default_model: str = "", tracker: UsageTracker | None = None) -> None:
        super().__init__(tracker=tracker)
        self.client = client
        self.default_model = default_model

    async def _raw_chat(self, **request: Any) -> tuple[Any, str]:
        raw = getattr(getattr(getattr(self.client, "chat", None), "completions", None), "with_raw_response", None)
        if raw is None:
            return await self.client.chat.completions.create(**request), ""
        response = await raw.create(**request)
        return response.parse(), str(response.headers.get("X-Orca-Request-Id", "") or "")

    def _to_response(self, model: str, response: Any, request_id: str) -> LLMResponse:
        usage_obj = getattr(response, "usage", None)
        usage = TokenUsage(
            prompt_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage_obj, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage_obj, "prompt_tokens", 0) or 0) + int(getattr(usage_obj, "completion_tokens", 0) or 0),
        )
        self.tracker.record(model, usage)
        message = response.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in getattr(message, "tool_calls", None) or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except ValueError:
                args = {}
            tool_calls.append(ToolCall(id=str(tc.id), name=str(tc.function.name), arguments=args))
        return LLMResponse(
            text=str(getattr(message, "content", None) or ""),
            tool_calls=tool_calls,
            usage=usage,
            model=model,
            provider=self.provider_name,
            request_id=request_id,
            raw=response,
        )

    async def generate_text(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        temperature: float | None = None,
    ) -> LLMResponse:
        chosen = model or self.default_model
        response, request_id = await self._raw_chat(
            model=chosen,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        return self._to_response(chosen, response, request_id)

    async def generate_structured(
        self,
        *,
        model: str,
        system: str,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
        parts: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], LLMResponse]:
        chosen = model or self.default_model
        response, request_id = await self._raw_chat(
            model=chosen,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            response_format={"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
        )
        resp = self._to_response(chosen, response, request_id)
        return _parse_json_payload(resp.text, schema_name), resp

    async def chat_with_tools(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        chosen = model or self.default_model
        kwargs: dict[str, Any] = {"model": chosen, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        response, request_id = await self._raw_chat(**kwargs)
        return self._to_response(chosen, response, request_id)

    async def health_check(self) -> bool:
        try:
            await self.client.get("/models", cast_to=dict)
            return True
        except Exception:  # noqa: BLE001
            return False


def create_provider(settings: LLMSettings, *, openai_client: Any = None, tracker: UsageTracker | None = None) -> LLMProvider:
    """Factory creating the configured `LLMProvider` instance."""
    if openai_client is not None:
        return OpenAICompatibleProvider(openai_client, default_model=settings.model, tracker=tracker)
    if settings.provider == "gemini":
        return GeminiProvider(
            api_key=settings.api_key,
            default_model=settings.model,
            max_retries=settings.max_retries,
            timeout=settings.timeout,
            tracker=tracker,
        )
    if settings.provider == "llamacpp":
        return LlamaCppProvider(
            base_url=settings.base_url,
            default_model=settings.model,
            api_key=settings.api_key,
            timeout=settings.timeout,
            tracker=tracker,
        )
    from openai import AsyncOpenAI

    if not settings.api_key:
        raise LLMAuthError("ORCAROUTER_API_KEY is not configured.", status_code=401, provider="orcarouter")
    client = AsyncOpenAI(base_url=settings.base_url, api_key=settings.api_key, max_retries=settings.max_retries, timeout=settings.timeout)
    return OpenAICompatibleProvider(client, default_model=settings.model, tracker=tracker)
