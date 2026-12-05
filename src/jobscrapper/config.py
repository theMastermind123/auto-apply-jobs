"""AIHawk's folder: the settings, environment configuration, and everything it remembers about one person's search."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

logger = logging.getLogger("jobscrapper.config")

CONFIG_FILE = "aihawk.yaml"
KEY_FILE = "key"

# Provider & model defaults (Gemini is primary; OrcaRouter kept for backward compatibility).
DEFAULT_LLM_PROVIDER = "gemini"
SUPPORTED_PROVIDERS = ("gemini", "llamacpp", "orcarouter")

LLM_PROVIDER_ENV = "LLM_PROVIDER"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_MODEL_ENV = "GEMINI_MODEL"
GEMINI_QUICK_MODEL_ENV = "GEMINI_QUICK_MODEL"
GEMINI_PRO_MODEL_ENV = "GEMINI_PRO_MODEL"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_QUICK_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_PRO_MODEL = "gemini-3.8-flash"

LLAMACPP_BASE_URL_ENV = "LLAMACPP_BASE_URL"
LLAMACPP_MODEL_ENV = "LLAMACPP_MODEL"
DEFAULT_LLAMACPP_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_LLAMACPP_MODEL = "local-model"

# Legacy OrcaRouter constants (kept for backward compatibility with existing plugins/configs/tests).
DEFAULT_BASE_URL = "https://api.orcarouter.ai/v1"
KEY_ENV = "ORCAROUTER_API_KEY"
KEY_URL = "https://www.orcarouter.ai/ref/ref_accd17afb78fc95ac4d7"
ORCA_DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
ORCA_DEFAULT_QUICK_MODEL = "google/gemini-3.5-flash"
ORCA_DEFAULT_DECISION_MODEL = "typesafe/jev-1.14"
GEMINI_KEY_URL = "https://aistudio.google.com/apikey"
DEFAULT_MODEL = DEFAULT_GEMINI_MODEL
DEFAULT_QUICK_MODEL = DEFAULT_GEMINI_QUICK_MODEL
DEFAULT_DECISION_MODEL = DEFAULT_GEMINI_MODEL

# Gmail OAuth2 environment keys.
GMAIL_CLIENT_ID_ENV = "GMAIL_CLIENT_ID"
GMAIL_CLIENT_SECRET_ENV = "GMAIL_CLIENT_SECRET"
GMAIL_TOKEN_FILE_ENV = "GMAIL_TOKEN_FILE"

# Application execution & safety controls.
# Set in the environment, an application is a trial: the form is filled and the send control named, and nothing is sent, nor
# counted. Read in one place, so what is sent and what is counted can never disagree about it.
DRY_RUN_ENV = "AIHAWK_DRY_RUN"
AUTO_APPLY_ENV = "AIHAWK_AUTO_APPLY"
AUTO_MIN_SCORE_ENV = "AIHAWK_AUTO_MIN_SCORE"
AUTO_DAILY_LIMIT_ENV = "AIHAWK_AUTO_DAILY_LIMIT"
PRIORITY_LOCATIONS_ENV = "AIHAWK_PRIORITY_LOCATIONS"
DEFAULT_PRIORITY_LOCATIONS = ("Tunisia", "France", "Remote")

# Secrets that must never leak into browser subprocess environments.
SENSITIVE_ENV_VARS = frozenset({GEMINI_API_KEY_ENV, KEY_ENV, GMAIL_CLIENT_SECRET_ENV, GMAIL_CLIENT_ID_ENV})

# The Hugging Face dataset the pipeline publishes to. It was GitHub's releases until 2026-11-08: see pipeline/publish.py.
DEFAULT_DATABASE = "https://huggingface.co/datasets/feder-cr/jobs/resolve/main/library/manifest.json"
# The manifest of the layout before 2026-11-09, which a settings file may still name: it means the default now.
OLD_DATABASE = "https://huggingface.co/datasets/feder-cr/jobs/resolve/main/manifest.json"
# A search looks back this many days by default: the owner's decision of 2026-11-09. The database holds 60.
DEFAULT_MAX_AGE_DAYS = 15


class ConfigError(Exception):
    """aihawk.yaml or a file it needs says something that cannot be used."""


def load_env(workspace: Path | None = None) -> None:
    """Load `.env` from the workspace first, then the working directory, without overriding explicit env vars."""
    if workspace is not None:
        ws_env = workspace / ".env"
        if ws_env.is_file():
            load_dotenv(dotenv_path=ws_env, override=False)
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)


@dataclass(frozen=True)
class Form:
    """One wording a title may use for a node. The weight says how surely that exact wording means the job."""

    text: str
    weight: float = 1.0


@dataclass(frozen=True)
class Node:
    """One facet of the job, and the wordings that stand for it. The weight says how telling the facet is; 0 only conditions arcs."""

    id: str
    weight: float
    forms: tuple[Form, ...]


@dataclass(frozen=True)
class Arc:
    """When or unless a node (or a phrase) is in the title, scale the nodes named in `then`; "*" scales the whole title."""

    then: tuple[tuple[str, float], ...]
    when: str = ""
    unless: str = ""


@dataclass(frozen=True)
class Plan:
    nodes: tuple[Node, ...] = ()
    arcs: tuple[Arc, ...] = ()


@dataclass(frozen=True)
class Filters:
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    cities: tuple[str, ...] = ()
    countries: tuple[str, ...] = ()
    priority_locations: tuple[str, ...] = DEFAULT_PRIORITY_LOCATIONS
    plan: Plan = field(default_factory=Plan)

    def titles(self) -> str:
        """What a person reads as the job titles searched: the first wording of each of the plan's first nodes, not their ids."""
        nodes = [node for node in self.plan.nodes if node.forms][:3]
        return ", ".join(node.forms[0].text for node in nodes) or ", ".join(self.include[:3])


@dataclass(frozen=True)
class LLMSettings:
    """Centralized LLM provider configuration resolved from environment variables and `aihawk.yaml`."""

    provider: str
    model: str
    quick_model: str
    pro_model: str
    decision_model: str
    api_key: str
    base_url: str
    timeout: float = 180.0
    max_retries: int = 5


@dataclass(frozen=True)
class GmailSettings:
    """OAuth2 credentials and token location for Gmail integration."""

    client_id: str
    client_secret: str
    token_file: Path


@dataclass(frozen=True)
class AutoApplyPolicy:
    """Explicit conditions required before automatic application submission is permitted."""

    enabled: bool = False
    min_match_score: int = 85
    daily_limit: int = 5
    allowed_methods: tuple[str, ...] = ("gmail", "browser")


@dataclass(frozen=True)
class Config:
    workspace: Path
    goals: str = ""
    database: str = DEFAULT_DATABASE
    max_age_days: int = DEFAULT_MAX_AGE_DAYS
    llm_provider: str = DEFAULT_LLM_PROVIDER
    model: str = DEFAULT_MODEL
    quick_model: str = DEFAULT_QUICK_MODEL
    decision_model: str = DEFAULT_DECISION_MODEL
    auto_apply: bool = False
    auto_min_score: int = 85
    auto_daily_limit: int = 5
    filters: Filters = field(default_factory=Filters)

    @property
    def cv(self) -> Path:
        return self.workspace / "cv.md"

    @property
    def profile_file(self) -> Path:
        return self.workspace / "profile.json"

    @property
    def answers_file(self) -> Path:
        """Where the answers were kept before they moved into the store: read once, to import them."""
        return self.workspace / "answers.yaml"

    @property
    def store_file(self) -> Path:
        return self.data_dir / "jobs.db"

    @property
    def data_dir(self) -> Path:
        return self.workspace / "data"

    @property
    def pfe_dir(self) -> Path:
        return self.data_dir / "pfe"

    @property
    def key_file(self) -> Path:
        return self.workspace / KEY_FILE

    @property
    def browser_profile(self) -> Path:
        """The one Firefox profile for everything the browser does: the person's sign-ins and the applications."""
        return self.workspace / "browser-profile"

    def active_provider(self) -> str:
        """Resolved LLM provider name (`gemini`, `llamacpp`, or `orcarouter`)."""
        env_provider = os.environ.get(LLM_PROVIDER_ENV, "").strip().lower()
        provider = env_provider or self.llm_provider.strip().lower() or DEFAULT_LLM_PROVIDER
        return provider if provider in SUPPORTED_PROVIDERS else DEFAULT_LLM_PROVIDER

    def key_env_name(self) -> str:
        """Environment variable that holds the active provider's API key."""
        provider = self.active_provider()
        if provider == "orcarouter":
            return KEY_ENV
        if provider == "llamacpp":
            return ""
        return GEMINI_API_KEY_ENV

    def api_key(self) -> str:
        """The active provider's key: from environment, or saved key file for API-key providers."""
        provider = self.active_provider()
        if provider == "llamacpp":
            return os.environ.get("LLAMACPP_API_KEY", "").strip() or "llamacpp-local"
        env_name = self.key_env_name()
        from_environment = os.environ.get(env_name, "").strip() if env_name else ""
        if from_environment:
            return from_environment
        return self.key_file.read_text(encoding="utf-8-sig").strip() if self.key_file.is_file() else ""

    def key_from_environment(self) -> bool:
        env_name = self.key_env_name()
        return bool(env_name and os.environ.get(env_name, "").strip())

    def needs_api_key(self) -> bool:
        return self.active_provider() != "llamacpp" and not self.api_key()

    def save_key(self, key: str) -> None:
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.key_file.touch(mode=0o600, exist_ok=True)
        self.key_file.write_text(key.strip(), encoding="utf-8")

    def llm_settings(self) -> LLMSettings:
        """Centralized LLM settings combining env vars and `aihawk.yaml`."""
        provider = self.active_provider()
        if provider == "gemini":
            model = os.environ.get(GEMINI_MODEL_ENV, "").strip() or self.model or DEFAULT_GEMINI_MODEL
            quick = os.environ.get(GEMINI_QUICK_MODEL_ENV, "").strip() or self.quick_model or DEFAULT_GEMINI_QUICK_MODEL
            pro = os.environ.get(GEMINI_PRO_MODEL_ENV, "").strip() or DEFAULT_GEMINI_PRO_MODEL
            decision = self.decision_model or model
            base_url = ""
        elif provider == "llamacpp":
            model = os.environ.get(LLAMACPP_MODEL_ENV, "").strip() or self.model or DEFAULT_LLAMACPP_MODEL
            quick = model
            pro = model
            decision = model
            base_url = os.environ.get(LLAMACPP_BASE_URL_ENV, "").strip() or DEFAULT_LLAMACPP_BASE_URL
        else:
            model = self.model or "deepseek/deepseek-v4.1-flash"
            quick = self.quick_model or "google/gemini-3.5-flash"
            pro = model
            decision = self.decision_model or "typesafe/jev-1.14"
            base_url = DEFAULT_BASE_URL
        return LLMSettings(
            provider=provider,
            model=model,
            quick_model=quick,
            pro_model=pro,
            decision_model=decision,
            api_key=self.api_key(),
            base_url=base_url,
        )

    def gmail_settings(self) -> GmailSettings:
        token_raw = os.environ.get(GMAIL_TOKEN_FILE_ENV, "").strip()
        token_file = Path(token_raw).expanduser() if token_raw else (self.data_dir / "gmail_token.enc")
        return GmailSettings(
            client_id=os.environ.get(GMAIL_CLIENT_ID_ENV, "").strip(),
            client_secret=os.environ.get(GMAIL_CLIENT_SECRET_ENV, "").strip(),
            token_file=token_file,
        )

    def auto_apply_policy(self) -> AutoApplyPolicy:
        env_auto = os.environ.get(AUTO_APPLY_ENV, "").strip().lower()
        enabled = self.auto_apply or env_auto in ("1", "true", "yes", "on")
        env_score = os.environ.get(AUTO_MIN_SCORE_ENV, "").strip()
        min_score = int(env_score) if env_score.isdigit() else self.auto_min_score
        env_limit = os.environ.get(AUTO_DAILY_LIMIT_ENV, "").strip()
        limit = int(env_limit) if env_limit.isdigit() else self.auto_daily_limit
        return AutoApplyPolicy(enabled=enabled, min_match_score=min_score, daily_limit=limit)


def dry_run() -> bool:
    """Whether this run is a trial that sends nothing."""
    return bool(os.environ.get(DRY_RUN_ENV, "").strip())


def default_home() -> Path:
    return Path.home() / ".jobscrapper"


def _words(value: object, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{name} must be a list of words")
    return tuple(value)


def _items(value: object, name: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ConfigError(f"{name} must be a list")
    return value


def _days(value: object, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a whole number of days, not {value!r}") from None


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a word or phrase, not {value!r}")
    return value


def _weight(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"{name} must be a number, 0 or more, not {value!r}")
    return float(value)


def _node(entry: object) -> Node:
    if not isinstance(entry, dict):
        raise ConfigError(f"a node needs id, weight and forms: {entry!r}")
    forms = tuple(_form(item) for item in _items(entry.get("forms"), "a node's forms"))
    return Node(_text(entry.get("id"), "a node's id"), _weight(entry.get("weight", 1.0), "a node's weight"), forms)


def _form(entry: object) -> Form:
    if not isinstance(entry, dict):
        raise ConfigError(f"a form needs text and weight: {entry!r}")
    return Form(_text(entry.get("text"), "a form's text"), _weight(entry.get("weight", 1.0), "a form's weight"))


def _arc(entry: object) -> Arc:
    if not isinstance(entry, dict):
        raise ConfigError(f"an arc needs when or unless, and then: {entry!r}")
    when = str(entry.get("when") or "")
    unless = str(entry.get("unless") or "")
    # Exactly one condition: an arc with both, or with neither, would not say what it means.
    if bool(when) == bool(unless):
        raise ConfigError(f"an arc needs exactly one of when or unless: {entry!r}")
    then = tuple(_target(item) for item in _items(entry.get("then"), "an arc's then"))
    return Arc(then, when, unless)


def _target(entry: object) -> tuple[str, float]:
    if not isinstance(entry, dict):
        raise ConfigError(f"a target needs target and multiplier: {entry!r}")
    multiplier = entry.get("multiplier")
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)):
        raise ConfigError(f"a multiplier must be a number, not {multiplier!r}")
    return _text(entry.get("target"), "a target"), float(multiplier)


def _plan(value: object) -> Plan:
    if value is None:
        return Plan()
    if not isinstance(value, dict):
        raise ConfigError("filters.plan must be a mapping with nodes and arcs")
    nodes = tuple(_node(entry) for entry in _items(value.get("nodes"), "filters.plan.nodes"))
    arcs = tuple(_arc(entry) for entry in _items(value.get("arcs"), "filters.plan.arcs"))
    ids = {node.id for node in nodes}
    for arc in arcs:
        for target, _ in arc.then:
            if target != "*" and target not in ids:
                raise ConfigError(f"an arc targets {target!r}, which is no node in filters.plan")
    return Plan(nodes, arcs)


def _priority_locations(raw_value: object) -> tuple[str, ...]:
    if raw_value is not None:
        return _words(raw_value, "filters.priority_locations")
    env_val = os.environ.get(PRIORITY_LOCATIONS_ENV, "").strip()
    if env_val:
        return tuple(part.strip() for part in env_val.split(",") if part.strip())
    return DEFAULT_PRIORITY_LOCATIONS


def load_config(workspace: Path) -> Config:
    """The settings in the folder. Nothing there yet is a new search, not an error."""
    load_env(workspace)
    env_provider = os.environ.get(LLM_PROVIDER_ENV, "").strip().lower()
    env_model = os.environ.get(GEMINI_MODEL_ENV, "").strip()
    env_quick = os.environ.get(GEMINI_QUICK_MODEL_ENV, "").strip()

    path = workspace / CONFIG_FILE
    if not path.is_file():
        provider = env_provider if env_provider in SUPPORTED_PROVIDERS else DEFAULT_LLM_PROVIDER
        if provider == "orcarouter":
            default_m, default_q, default_d = ORCA_DEFAULT_MODEL, ORCA_DEFAULT_QUICK_MODEL, ORCA_DEFAULT_DECISION_MODEL
        elif provider == "llamacpp":
            local_m = os.environ.get(LLAMACPP_MODEL_ENV, "").strip() or DEFAULT_LLAMACPP_MODEL
            default_m = default_q = default_d = local_m
        else:
            default_m = env_model or DEFAULT_GEMINI_MODEL
            default_q = env_quick or DEFAULT_GEMINI_QUICK_MODEL
            default_d = default_m
        return Config(
            workspace=workspace,
            llm_provider=provider,
            model=default_m,
            quick_model=default_q,
            decision_model=default_d,
            filters=Filters(priority_locations=_priority_locations(None)),
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping of settings")

    filters = raw.get("filters") or {}
    if not isinstance(filters, dict):
        raise ConfigError("filters must be a mapping with include, exclude, locations, cities, countries and plan")

    raw_provider = str(raw.get("llm_provider") or "").strip().lower()
    provider = env_provider or raw_provider or DEFAULT_LLM_PROVIDER
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(f"llm_provider must be one of {', '.join(SUPPORTED_PROVIDERS)}, not {provider!r}")

    default_m = env_model or DEFAULT_MODEL
    default_q = env_quick or DEFAULT_QUICK_MODEL
    default_d = DEFAULT_DECISION_MODEL
    if provider == "orcarouter":
        default_m, default_q, default_d = ORCA_DEFAULT_MODEL, ORCA_DEFAULT_QUICK_MODEL, ORCA_DEFAULT_DECISION_MODEL
    elif provider == "llamacpp":
        local_m = os.environ.get(LLAMACPP_MODEL_ENV, "").strip() or DEFAULT_LLAMACPP_MODEL
        default_m = default_q = default_d = local_m
    cfg = Config(
        workspace=workspace,
        goals=str(raw.get("goals") or ""),
        database=DEFAULT_DATABASE if str(raw.get("database") or OLD_DATABASE) == OLD_DATABASE else str(raw["database"]),
        max_age_days=_days(raw.get("max_age_days", DEFAULT_MAX_AGE_DAYS), "max_age_days"),
        llm_provider=provider,
        model=str(raw.get("model") or default_m),
        quick_model=str(raw.get("quick_model") or default_q),
        decision_model=str(raw.get("decision_model") or default_d),
        auto_apply=bool(raw.get("auto_apply", False)),
        auto_min_score=int(raw.get("auto_min_score", 85)),
        auto_daily_limit=int(raw.get("auto_daily_limit", 5)),
        filters=Filters(
            _words(filters.get("include"), "filters.include"),
            _words(filters.get("exclude"), "filters.exclude"),
            _words(filters.get("locations"), "filters.locations"),
            _words(filters.get("cities"), "filters.cities"),
            _words(filters.get("countries"), "filters.countries"),
            _priority_locations(filters.get("priority_locations")),
            _plan(filters.get("plan")),
        ),
    )
    logger.debug("Loaded config workspace=%s provider=%s model=%s quick_model=%s", workspace, provider, cfg.model, cfg.quick_model)
    return cfg
