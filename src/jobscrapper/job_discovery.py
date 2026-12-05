"""Multi-source job discovery with deduplication, expiration detection, and Tunisia/France/Remote prioritization."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

from jobscrapper.config import DEFAULT_PRIORITY_LOCATIONS, Filters
from jobscrapper.database import Job, posting_keys
from jobscrapper.database import search as search_library
from jobscrapper.library import Library
from jobscrapper.liveness import posting_is_closed

logger = logging.getLogger("jobscrapper.discovery")

USER_AGENT = "AIHawk-PersonalAssistant/1.0 (+https://github.com/feder-cr/Jobs_Applier_AI_Agent)"
EXPIRED_PHRASES = (
    "no longer accepting applications",
    "position has been filled",
    "job is closed",
    "posting has expired",
    "application deadline has passed",
    "offre expirée",
    "poste pourvu",
)

# Hosts/paths that must never be scraped by bypassing auth/anti-bot controls.
DISALLOWED_AUTH_PATHS = ("/login", "/signin", "/checkpoint", "/authwall", "/uas/login")

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ai_ml": ("machine learning", "deep learning", "ai ", "artificial intelligence", "data scientist", "nlp", "llm", "mlops", "computer vision"),
    "cybersecurity": ("cybersecurity", "security engineer", "pentest", "soc", "appsec", "infosec", "vulnerability", "threat"),
    "software_engineering": ("software engineer", "backend", "frontend", "full stack", "fullstack", "python", "developer", "devops", "cloud"),
    "pfe_internship": ("pfe", "stage", "intern", "internship", "stagiaire", "projet de fin"),
}


@dataclass(frozen=True)
class DiscoveredOpportunity:
    """Normalized opportunity discovered from any integrated or public source."""

    title: str
    company: str
    location: str
    url: str
    apply_url: str
    source: str
    source_url: str
    description: str = ""
    country: str = ""
    category: str = ""
    published_at: str = ""
    expires_at: str = ""
    is_remote: bool = False
    is_expired: bool = False
    lexical: float = 0.0
    priority_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_job(self) -> Job:
        return Job(
            id=self.url,
            company=self.company,
            title=self.title,
            location=self.location,
            url=self.url,
            apply_url=self.apply_url or self.url,
            description=self.description,
            lexical=self.lexical,
        )


def is_permitted_public_url(url: str) -> bool:
    """Refuse non-HTTP URLs and login/authwall paths to avoid unauthorized scraping."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    path = parts.path.lower()
    return not any(marker in path for marker in DISALLOWED_AUTH_PATHS)


def infer_category(title: str, description: str = "") -> str:
    text = f" {title} {description[:600]} ".lower()
    for category, words in CATEGORY_KEYWORDS.items():
        if any(word in text for word in words):
            return category
    return "general"


def infer_remote(location: str, title: str = "", description: str = "") -> bool:
    text = f"{location} {title} {description[:400]}".lower()
    return any(word in text for word in ("remote", "télétravail", "teletravail", "anywhere", "work from home"))


def is_opportunity_expired(
    *,
    title: str = "",
    description: str = "",
    expires_at: str = "",
    now: datetime | None = None,
) -> bool:
    """Detect expiration via explicit deadline timestamp or closure text."""
    current = now or datetime.now(UTC)
    if expires_at:
        try:
            dt = datetime.fromisoformat(expires_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            if dt < current:
                return True
        except ValueError:
            pass
    text = f"{title}\n{description[:1500]}".lower()
    return any(phrase in text for phrase in EXPIRED_PHRASES)


def _content_fingerprint(opp: DiscoveredOpportunity) -> tuple[str, str, str]:
    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    return (_norm(opp.company), _norm(opp.title), _norm(opp.location))


def deduplicate_opportunities(items: Iterable[DiscoveredOpportunity]) -> list[DiscoveredOpportunity]:
    """Remove duplicate postings by canonical URL key (`key.sql`) and `(company, title, location)` fingerprint."""
    items_list = list(items)
    if not items_list:
        return []
    keys = posting_keys([item.url for item in items_list])
    seen_keys: set[str] = set()
    seen_fps: set[tuple[str, str, str]] = set()
    unique: list[DiscoveredOpportunity] = []
    for item, key in zip(items_list, keys, strict=True):
        fp = _content_fingerprint(item)
        if key in seen_keys or (all(fp[:2]) and fp in seen_fps):
            continue
        seen_keys.add(key)
        if all(fp[:2]):
            seen_fps.add(fp)
        unique.append(item)
    return unique


def priority_boost(
    opp: DiscoveredOpportunity,
    priority_locations: tuple[str, ...] = DEFAULT_PRIORITY_LOCATIONS,
) -> float:
    """Score location/remote priority, prioritizing Tunisia, France, and Remote."""
    text = f"{opp.location} {opp.country} {opp.title}".lower()
    score = 0.0
    for idx, region in enumerate(priority_locations):
        reg = region.lower().strip()
        if not reg:
            continue
        if reg == "remote" and opp.is_remote:
            score += max(0.2, 1.0 - idx * 0.15)
        elif (
            reg in text
            or (reg == "tunisia" and (any(w in text for w in ("tunisie", "tunis", "sfax", "sousse")) or opp.country.upper() == "TN" or re.search(r"\btn\b", text)))
            or (reg == "france" and (any(w in text for w in ("paris", "lyon", "toulouse", "marseille", "lille")) or opp.country.upper() == "FR" or re.search(r"\bfr\b", text)))
        ):
            score += max(0.3, 1.2 - idx * 0.15)
    return round(score, 3)


def filter_and_prioritize(
    opportunities: Iterable[DiscoveredOpportunity],
    *,
    locations: tuple[str, ...] = (),
    categories: tuple[str, ...] = (),
    priority_locations: tuple[str, ...] = DEFAULT_PRIORITY_LOCATIONS,
    include_expired: bool = False,
) -> list[DiscoveredOpportunity]:
    """Filter out expired postings (unless requested), apply location/category filters, and sort by priority."""
    loc_terms = [loc.lower().strip() for loc in locations if loc.strip()]
    cat_terms = {cat.lower().strip() for cat in categories if cat.strip()}
    kept: list[DiscoveredOpportunity] = []

    for opp in opportunities:
        if not include_expired and opp.is_expired:
            continue
        cat = opp.category or infer_category(opp.title, opp.description)
        if cat_terms and cat.lower() not in cat_terms:
            continue
        if loc_terms:
            hay = f"{opp.location} {opp.country}".lower()
            if not any(term in hay or (term == "remote" and opp.is_remote) for term in loc_terms):
                continue
        boost = priority_boost(opp, priority_locations)
        kept.append(
            DiscoveredOpportunity(
                **{
                    **opp.__dict__,
                    "category": cat,
                    "priority_score": boost,
                }
            )
        )

    kept.sort(key=lambda item: (item.priority_score, item.lexical, item.published_at), reverse=True)
    return kept


class DiscoverySource(ABC):
    """Interface for pluggable job discovery sources."""

    source_name: str = "source"

    @abstractmethod
    async def fetch(self) -> list[DiscoveredOpportunity]:
        """Fetch public opportunities from this source."""


class LibraryDiscoverySource(DiscoverySource):
    """Wraps AIHawk's existing DuckDB/Parquet local job library."""

    source_name = "aihawk_library"

    def __init__(self, library: Library, filters: Filters, max_age_days: int, limit: int = 600) -> None:
        self.library = library
        self.filters = filters
        self.max_age_days = max_age_days
        self.limit = limit

    async def fetch(self) -> list[DiscoveredOpportunity]:
        jobs = await asyncio.to_thread(search_library, self.library, self.filters, self.max_age_days, self.limit)
        if not jobs:
            return []
        descriptions = await asyncio.to_thread(self.library.descriptions, [job.url for job in jobs])
        out: list[DiscoveredOpportunity] = []
        for job, desc in zip(jobs, descriptions, strict=True):
            full_desc = desc or job.description
            out.append(
                DiscoveredOpportunity(
                    title=job.title,
                    company=job.company,
                    location=job.location,
                    url=job.url,
                    apply_url=job.apply_url,
                    source=self.source_name,
                    source_url=job.url,
                    description=full_desc,
                    category=infer_category(job.title, full_desc),
                    is_remote=infer_remote(job.location, job.title, full_desc),
                    is_expired=is_opportunity_expired(title=job.title, description=full_desc),
                    lexical=job.lexical,
                )
            )
        return out


class GreenhouseBoardSource(DiscoverySource):
    """Public Greenhouse Job Board JSON API (`boards-api.greenhouse.io`)."""

    source_name = "greenhouse_public"

    def __init__(self, board_token: str, http_client: httpx.AsyncClient | None = None) -> None:
        self.board_token = board_token
        self._client = http_client

    async def fetch(self) -> list[DiscoveredOpportunity]:
        url = f"https://boards-api.greenhouse.io/v1/boards/{self.board_token}/jobs?content=true"
        data = await _get_json(url, self._client)
        out: list[DiscoveredOpportunity] = []
        for item in data.get("jobs") or []:
            loc = str((item.get("location") or {}).get("name") or "")
            desc = html.unescape(re.sub(r"<[^>]+>", " ", str(item.get("content") or ""))).strip()
            job_url = str(item.get("absolute_url") or "")
            if not is_permitted_public_url(job_url):
                continue
            title = str(item.get("title") or "")
            out.append(
                DiscoveredOpportunity(
                    title=title,
                    company=self.board_token,
                    location=loc,
                    url=job_url,
                    apply_url=job_url,
                    source=self.source_name,
                    source_url=url,
                    description=desc,
                    published_at=str(item.get("updated_at") or ""),
                    category=infer_category(title, desc),
                    is_remote=infer_remote(loc, title, desc),
                    is_expired=is_opportunity_expired(title=title, description=desc),
                )
            )
        return out


class LeverBoardSource(DiscoverySource):
    """Public Lever postings API (`api.lever.co/v0/postings/<company>`)."""

    source_name = "lever_public"

    def __init__(self, company: str, http_client: httpx.AsyncClient | None = None) -> None:
        self.company = company
        self._client = http_client

    async def fetch(self) -> list[DiscoveredOpportunity]:
        url = f"https://api.lever.co/v0/postings/{self.company}?mode=json"
        data = await _get_json(url, self._client)
        items = data if isinstance(data, list) else []
        out: list[DiscoveredOpportunity] = []
        for item in items:
            cats = item.get("categories") or {}
            loc = str(cats.get("location") or "")
            job_url = str(item.get("hostedUrl") or "")
            if not is_permitted_public_url(job_url):
                continue
            title = str(item.get("text") or "")
            desc = str(item.get("descriptionPlain") or item.get("description") or "")
            created = item.get("createdAt")
            pub = datetime.fromtimestamp(created / 1000, tz=UTC).isoformat() if isinstance(created, (int, float)) else ""
            out.append(
                DiscoveredOpportunity(
                    title=title,
                    company=self.company,
                    location=loc,
                    url=job_url,
                    apply_url=str(item.get("applyUrl") or job_url),
                    source=self.source_name,
                    source_url=url,
                    description=desc,
                    published_at=pub,
                    category=infer_category(title, desc),
                    is_remote=infer_remote(loc, title, desc),
                    is_expired=is_opportunity_expired(title=title, description=desc),
                )
            )
        return out


class ArbeitnowPublicSource(DiscoverySource):
    """Arbeitnow public job board JSON API (EU / France / Remote listings)."""

    source_name = "arbeitnow_public"

    def __init__(self, max_pages: int = 1, http_client: httpx.AsyncClient | None = None) -> None:
        self.max_pages = max_pages
        self._client = http_client

    async def fetch(self) -> list[DiscoveredOpportunity]:
        out: list[DiscoveredOpportunity] = []
        for page in range(1, self.max_pages + 1):
            url = f"https://www.arbeitnow.com/api/job-board-api?page={page}"
            data = await _get_json(url, self._client)
            rows = data.get("data") or []
            if not rows:
                break
            for item in rows:
                job_url = str(item.get("url") or "")
                if not is_permitted_public_url(job_url):
                    continue
                title = str(item.get("title") or "")
                loc = str(item.get("location") or "")
                desc = html.unescape(re.sub(r"<[^>]+>", " ", str(item.get("description") or ""))).strip()
                out.append(
                    DiscoveredOpportunity(
                        title=title,
                        company=str(item.get("company_name") or ""),
                        location=loc,
                        url=job_url,
                        apply_url=job_url,
                        source=self.source_name,
                        source_url=url,
                        description=desc,
                        published_at=str(item.get("created_at") or ""),
                        category=infer_category(title, desc),
                        is_remote=bool(item.get("remote")) or infer_remote(loc, title, desc),
                        is_expired=is_opportunity_expired(title=title, description=desc),
                    )
                )
        return out


class CompanyCareerPageSource(DiscoverySource):
    """Extracts standard schema.org `JobPosting` JSON-LD entries from public company career pages."""

    source_name = "company_career_page"
    _LD_JSON_RE = re.compile(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.DOTALL | re.IGNORECASE)

    def __init__(self, urls: list[str], http_client: httpx.AsyncClient | None = None) -> None:
        self.urls = [u for u in urls if is_permitted_public_url(u)]
        self._client = http_client

    async def fetch(self) -> list[DiscoveredOpportunity]:
        out: list[DiscoveredOpportunity] = []
        for page_url in self.urls:
            try:
                body = await _get_text(page_url, self._client)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to fetch career page %s: %s", page_url, exc)
                continue
            out.extend(self.parse_json_ld(body, page_url))
        return out

    @classmethod
    def parse_json_ld(cls, html_text: str, page_url: str) -> list[DiscoveredOpportunity]:
        out: list[DiscoveredOpportunity] = []
        for match in cls._LD_JSON_RE.finditer(html_text):
            try:
                payload = json.loads(match.group(1))
            except ValueError:
                continue
            nodes = payload if isinstance(payload, list) else (payload.get("@graph") if isinstance(payload, dict) and isinstance(payload.get("@graph"), list) else [payload])
            for node in nodes:
                if not isinstance(node, dict) or node.get("@type") != "JobPosting":
                    continue
                title = str(node.get("title") or "")
                org = node.get("hiringOrganization") or {}
                company = str(org.get("name") if isinstance(org, dict) else org or "")
                loc_obj = node.get("jobLocation") or {}
                if isinstance(loc_obj, list):
                    loc_obj = loc_obj[0] if loc_obj else {}
                addr = loc_obj.get("address") if isinstance(loc_obj, dict) else {}
                country = str(addr.get("addressCountry") or "") if isinstance(addr, dict) else ""
                loc = ", ".join(str(addr.get(k) or "") for k in ("addressLocality", "addressCountry") if isinstance(addr, dict) and addr.get(k))
                job_url = str(node.get("url") or page_url)
                if not is_permitted_public_url(job_url):
                    continue
                desc = html.unescape(re.sub(r"<[^>]+>", " ", str(node.get("description") or ""))).strip()
                expires = str(node.get("validThrough") or "")
                out.append(
                    DiscoveredOpportunity(
                        title=title,
                        company=company,
                        location=loc,
                        country=country,
                        url=job_url,
                        apply_url=job_url,
                        source=cls.source_name,
                        source_url=page_url,
                        description=desc,
                        published_at=str(node.get("datePosted") or ""),
                        expires_at=expires,
                        category=infer_category(title, desc),
                        is_remote=node.get("jobLocationType") == "TELECOMMUTE" or infer_remote(loc, title, desc),
                        is_expired=is_opportunity_expired(title=title, description=desc, expires_at=expires),
                    )
                )
        return out


async def _get_json(url: str, client: httpx.AsyncClient | None) -> Any:
    if client is not None:
        resp = await client.get(url, headers={"User-Agent": USER_AGENT}, timeout=20.0)
        resp.raise_for_status()
        return resp.json()
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as own:
        resp = await own.get(url, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        return resp.json()


async def _get_text(url: str, client: httpx.AsyncClient | None) -> str:
    if client is not None:
        resp = await client.get(url, headers={"User-Agent": USER_AGENT}, timeout=20.0)
        resp.raise_for_status()
        return resp.text
    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as own:
        resp = await own.get(url, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        return resp.text


class JobDiscoveryService:
    """Aggregates multiple `DiscoverySource`s with deduplication, liveness checks, and priority ranking."""

    def __init__(self, sources: list[DiscoverySource]) -> None:
        self.sources = sources

    async def discover(
        self,
        *,
        locations: tuple[str, ...] = (),
        categories: tuple[str, ...] = (),
        priority_locations: tuple[str, ...] = DEFAULT_PRIORITY_LOCATIONS,
        check_liveness: bool = False,
    ) -> list[DiscoveredOpportunity]:
        results = await asyncio.gather(*(self._safe_fetch(source) for source in self.sources))
        combined = [opp for batch in results for opp in batch]
        deduped = deduplicate_opportunities(combined)
        if check_liveness and deduped:
            closed_flags = await asyncio.gather(*(posting_is_closed(opp.url) for opp in deduped))
            deduped = [
                DiscoveredOpportunity(**{**opp.__dict__, "is_expired": opp.is_expired or closed})
                for opp, closed in zip(deduped, closed_flags, strict=True)
            ]
        return filter_and_prioritize(
            deduped,
            locations=locations,
            categories=categories,
            priority_locations=priority_locations,
        )

    @staticmethod
    async def _safe_fetch(source: DiscoverySource) -> list[DiscoveredOpportunity]:
        try:
            return await source.fetch()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Discovery source %s failed: %s", source.source_name, exc)
            return []
