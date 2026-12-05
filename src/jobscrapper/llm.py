"""LLM client bridge, token/cost accounting, and user-facing error translation across Gemini, llama.cpp, and OrcaRouter."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from jobscrapper.config import DEFAULT_BASE_URL, GEMINI_KEY_URL, KEY_URL, Config, ConfigError
from jobscrapper.llm_provider import (
    LLMAuthError,
    LLMBadRequestError,
    LLMError,
    LLMProvider,
    LLMQuotaError,
    LLMRateLimitError,
    LLMResponse,
    LLMTransientError,
    OpenAICompatibleProvider,
    create_provider,
)

# The SDK's own default is ten minutes a try, and a model that hangs would hold a request that long.
TIMEOUT = 180.0

# A spend's total and tokens at one moment: see Spend.mark.
Mark = tuple[float, dict[str, tuple[int, int]]]


class _CompatMessage:
    """OpenAI-compatible assistant message shim for `LLMProvider` responses."""

    def __init__(self, content: str, tool_calls: list[Any]) -> None:
        self.content = content or None
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": "assistant"}
        if self.content is not None or not exclude_none:
            payload["content"] = self.content
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                }
                for tc in self.tool_calls
            ]
        return payload


def _to_compat_response(response: LLMResponse) -> SimpleNamespace:
    tool_calls = [
        SimpleNamespace(
            id=tc.id,
            function=SimpleNamespace(name=tc.name, arguments=json.dumps(tc.arguments, ensure_ascii=False)),
        )
        for tc in response.tool_calls
    ]
    message = _CompatMessage(response.text, tool_calls)
    usage = SimpleNamespace(
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=response.usage.cached_tokens),
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class Spend:
    """Tracks model call costs (when pricing is available) and token usage per model across calls."""

    def __init__(self) -> None:
        self.prices: dict[str, tuple[float, float, float]] = {}  # per token: prompt, completion, cached prompt
        self.total = 0.0
        self.unpriced = 0
        self.loaded = False
        self.pending: list[tuple[str, float]] = []
        self.tokens: dict[str, tuple[int, int]] = {}

    async def load_prices(self, client: Any) -> None:
        """Load gateway pricing once when using an OpenAI/OrcaRouter gateway; no-op for Gemini/local providers."""
        if self.loaded:
            return
        self.loaded = True
        if isinstance(client, LLMProvider) and not isinstance(client, OpenAICompatibleProvider):
            return
        target = client.client if isinstance(client, OpenAICompatibleProvider) else client
        if not hasattr(target, "get"):
            return
        try:
            listed = await target.get("/models", cast_to=dict)
        except Exception:  # noqa: BLE001
            return
        for model in (listed.get("data") or []) if isinstance(listed, dict) else []:
            pricing = model.get("pricing") or {}
            try:
                self.prices[model["id"]] = (float(pricing["prompt"]), float(pricing["completion"]), float(pricing.get("input_cache_read") or pricing["prompt"]))
            except (KeyError, TypeError, ValueError):
                continue

    def note(self, model: str, usage: Any, request_id: str = "") -> float:
        """Record one call's token usage and estimated cost."""
        if usage is None:
            if request_id:
                self.pending.append((request_id, 0.0))
            return 0.0
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        taken, given = self.tokens.get(model, (0, 0))
        self.tokens[model] = (taken + prompt, given + completion)
        estimate = 0.0
        if (price := self.prices.get(model)) is not None:
            details = getattr(usage, "prompt_tokens_details", None)
            cached = int(getattr(details, "cached_tokens", 0) or 0)
            estimate = (prompt - cached) * price[0] + cached * price[2] + completion * price[1]
            self.total += estimate
        else:
            self.unpriced += 1
        if request_id:
            self.pending.append((request_id, estimate))
        return estimate

    def mark(self) -> Mark:
        return self.total, dict(self.tokens)

    def since(self, mark: Mark) -> tuple[float, dict[str, tuple[int, int]]]:
        total, before = mark
        used = {}
        for model, (taken, given) in self.tokens.items():
            taken_before, given_before = before.get(model, (0, 0))
            if (taken, given) != (taken_before, given_before):
                used[model] = (taken - taken_before, given - given_before)
        return self.total - total, used

    async def settle(self, client: Any) -> None:
        pending, self.pending = self.pending, []
        if isinstance(client, LLMProvider) and not isinstance(client, OpenAICompatibleProvider):
            return
        target = client.client if isinstance(client, OpenAICompatibleProvider) else client
        if not hasattr(target, "get"):
            return
        for request_id, estimate in pending:
            charged: float | None
            try:
                record = await target.get(f"/generation?id={request_id}", cast_to=dict)
                charged = float(record["data"]["total_cost"])
            except Exception:  # noqa: BLE001
                charged = None
            if charged is None:
                continue
            if estimate == 0.0 and self.unpriced:
                self.unpriced -= 1
            self.total += charged - estimate


SPEND = Spend()


async def chat(client: Any, **request: Any) -> tuple[Any, str]:
    """One chat completion routed through either `LLMProvider` or an `AsyncOpenAI`-compatible client."""
    if isinstance(client, LLMProvider):
        model = str(request.get("model") or getattr(client, "default_model", ""))
        messages = list(request.get("messages") or [])
        tools = request.get("tools")
        response = await client.chat_with_tools(model=model, messages=messages, tools=tools)
        return _to_compat_response(response), response.request_id
    raw = getattr(getattr(getattr(client, "chat", None), "completions", None), "with_raw_response", None)
    if raw is None:
        return await client.chat.completions.create(**request), ""
    response = await raw.create(**request)
    return response.parse(), str(response.headers.get("X-Orca-Request-Id", "") or "")


def money(cost: float) -> str:
    """A cost as a person says it: under a cent, 4 cents, 1.20 $."""
    if cost < 0.005:
        return "under a cent"
    if cost < 1:
        return f"{cost * 100:.0f} cents"
    return f"{cost:.2f} $"


def refused(error: BaseException) -> bool:
    """Whether the provider refused the API key."""
    return isinstance(error, (AuthenticationError, LLMAuthError))


def not_answering(error: BaseException) -> bool:
    """Whether the service failed transiently (network, rate limit, timeout, 5xx)."""
    if isinstance(error, (APIConnectionError, RateLimitError, APITimeoutError, LLMRateLimitError, LLMTransientError)):
        return True
    return isinstance(error, APIStatusError) and (error.status_code == 408 or error.status_code >= 500)


def account_problem(error: BaseException) -> bool:
    """Whether the service refused for account/quota/billing/permission issues."""
    if isinstance(error, LLMQuotaError):
        return True
    return isinstance(error, APIStatusError) and error.status_code in (402, 403, 404)


def no_credit(error: BaseException) -> bool:
    """Whether the account has no credit: 402 or LLMQuotaError."""
    return isinstance(error, LLMQuotaError) or (isinstance(error, APIStatusError) and error.status_code == 402)


REQUEST_ID = re.compile(r"\s*\(request id: [^)]*\)\s*$")
KEY_SHAPE = re.compile(r"(?:sk-|AIza)[A-Za-z0-9_\-]{6,}")
REFUSAL_WORDS = 120
CODE_SHAPE = re.compile(r"[A-Za-z0-9_.\-]{1,60}")


def reply(error: BaseException) -> tuple[str, str]:
    body = getattr(error, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    given = body if isinstance(body, dict) else {}
    code = given.get("code")
    message = given.get("message")
    own = str(getattr(error, "message", "") or "")
    return (str(code) if code is not None else ""), (message if isinstance(message, str) else own)


ACCOUNT_CAUSES = frozenset({"no_credit", "free_calls_used", "key_limit", "spend_limit", "budget", "model_not_allowed", "refused_other"})


def cause(error: BaseException) -> str:
    if isinstance(error, LLMQuotaError):
        return "no_credit"
    if not isinstance(error, APIStatusError):
        return ""
    code, message = reply(error)
    if error.status_code == 402:
        return "free_calls_used" if code == "free_quota_exhausted" else "no_credit"
    if error.status_code != 403:
        return ""
    if code == "pre_consume_token_quota_failed" or "token quota is not enough" in message:
        return "key_limit"
    if "token cycle spend limit reached" in message:
        return "spend_limit"
    if code == "budget_exceeded":
        return "budget"
    if "has no access to model" in message:
        return "model_not_allowed"
    return "refused_other"


def error_name(error: BaseException) -> str:
    name = type(error).__name__
    if isinstance(error, LLMError) and error.status_code:
        return f"{name} {error.status_code}"
    if not isinstance(error, APIStatusError):
        return name
    code, _ = reply(error)
    return " ".join([name, str(error.status_code), *([code] if CODE_SHAPE.fullmatch(code) else [])])


def refusal_in_words(error: BaseException) -> str:
    _, message = reply(error)
    message = KEY_SHAPE.sub("sk-…", REQUEST_ID.sub("", message)).strip()
    if message.startswith("Error code:"):
        return ""
    return message if len(message) <= REFUSAL_WORDS else message[: REFUSAL_WORDS - 1].rstrip() + "…"


def known(error: BaseException) -> bool:
    return (
        isinstance(
            error,
            (
                APIConnectionError,
                RateLimitError,
                InternalServerError,
                BadRequestError,
                LLMAuthError,
                LLMRateLimitError,
                LLMTransientError,
                LLMBadRequestError,
                LLMQuotaError,
            ),
        )
        or account_problem(error)
    )


def explain(error: Exception, step: str = "press → to go on.") -> str:
    if isinstance(error, LLMQuotaError):
        return f"Your AI account has no quota or credit left. Check your plan, then {step}"
    why = cause(error)
    if why == "no_credit":
        return f"Your OrcaRouter account has no credit yet. Add about $5 at orcarouter.ai, then {step}"
    if why == "free_calls_used":
        return f"The free calls for today are used up. Add credit at orcarouter.ai, then {step}"
    after = f" Then {step}"
    if why == "key_limit":
        return f"This key's own limit is used up. Raise it, or make a new key, at orcarouter.ai.{after}"
    if why == "spend_limit":
        return f"This key reached its spending limit for now. Raise it at orcarouter.ai, or wait until it resets.{after}"
    if why == "budget":
        return f"Your OrcaRouter budget for this month is used up.{after}"
    if why == "model_not_allowed":
        return f"This key is not allowed to use the models AIHawk needs. Make a key with no model restriction at orcarouter.ai.{after}"
    if why == "refused_other":
        said = refusal_in_words(error)
        return f"OrcaRouter refused this key for the request{': ' + said.rstrip('.') if said else ''}.{after}"
    if account_problem(error):
        return f"The AI service refused the request. Check your OrcaRouter account at orcarouter.ai, then {step}"
    if isinstance(error, APITimeoutError):
        return "The AI service did not answer in time. Try again in a moment."
    if isinstance(error, (APIConnectionError, LLMTransientError)):
        if getattr(error, "status_code", 0) >= 500:
            return "The AI service has a problem on its side. Try again in a few minutes."
        return "Cannot reach the AI service. Check your internet connection."
    if isinstance(error, (RateLimitError, LLMRateLimitError)):
        return "The AI service is busy. Wait a minute."
    if isinstance(error, InternalServerError):
        return "The AI service has a problem on its side. Try again in a few minutes."
    if isinstance(error, (BadRequestError, LLMBadRequestError)):
        return "The AI service did not accept the request."
    if isinstance(error, (AuthenticationError, LLMAuthError)):
        return "The AI service refused the API key."
    return "Something went wrong. Try again in a moment."


def make_provider(config: Config, *, client: Any = None) -> LLMProvider:
    """Create an `LLMProvider` from `Config` (wrapping `client` if already supplied, e.g. in tests)."""
    if isinstance(client, LLMProvider):
        return client
    settings = config.llm_settings()
    if client is not None:
        return OpenAICompatibleProvider(client, default_model=settings.model)
    if config.needs_api_key():
        env_name = config.key_env_name()
        url = GEMINI_KEY_URL if settings.provider == "gemini" else KEY_URL
        raise ConfigError(f"no model key: set {env_name} (create one at {url})")
    try:
        return create_provider(settings)
    except LLMAuthError as error:
        raise ConfigError(str(error)) from error


def make_client(config: Config) -> Any:
    """Create the configured client (`LLMProvider` for Gemini/llama.cpp, or `AsyncOpenAI` for OrcaRouter)."""
    settings = config.llm_settings()
    if config.needs_api_key():
        env_name = config.key_env_name()
        url = GEMINI_KEY_URL if settings.provider == "gemini" else KEY_URL
        raise ConfigError(f"no model key: set {env_name} (create one at {url})")
    if settings.provider == "orcarouter":
        return AsyncOpenAI(base_url=DEFAULT_BASE_URL, api_key=settings.api_key, max_retries=5, timeout=TIMEOUT)
    return make_provider(config)


async def structured(client: Any, model: str, system: str, user: str, name: str, schema: dict[str, Any]) -> dict[str, Any]:
    """One answer that follows `schema`. Supports both `LLMProvider` and `AsyncOpenAI`-shaped clients."""
    if isinstance(client, LLMProvider):
        parsed, response = await client.generate_structured(model=model, system=system, prompt=user, schema_name=name, schema=schema)
        SPEND.note(
            model,
            SimpleNamespace(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                prompt_tokens_details=SimpleNamespace(cached_tokens=response.usage.cached_tokens),
            ),
            response.request_id,
        )
        return parsed

    response, request_id = await chat(
        client,
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
    )
    SPEND.note(model, getattr(response, "usage", None), request_id)
    content = response.choices[0].message.content
    if not content:
        raise ValueError(f"the model gave no {name}")
    return json.loads(content)
