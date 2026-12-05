"""Tests for CV intelligence, deterministic+Gemini hybrid matching, and multi-source job discovery."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from jobscrapper.database import Job
from jobscrapper.job_discovery import (
    ArbeitnowPublicSource,
    CompanyCareerPageSource,
    DiscoveredOpportunity,
    GreenhouseBoardSource,
    JobDiscoveryService,
    LeverBoardSource,
    deduplicate_opportunities,
    filter_and_prioritize,
    is_opportunity_expired,
    is_permitted_public_url,
)
from jobscrapper.job_matching import MatchReport, compute_deterministic_score, evaluate_job, score_to_five_scale
from jobscrapper.llm_provider import LLMProvider, LLMResponse, TokenUsage
from jobscrapper.resume_intelligence import (
    AcademicProject,
    CandidateProfile,
    ExperienceItem,
    analyze_resume,
    load_profile,
    save_profile,
)


class _StubProvider(LLMProvider):
    provider_name = "stub"

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        super().__init__()
        self.payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    async def generate_text(self, *, model: str, system: str, prompt: str, temperature: float | None = None) -> LLMResponse:
        return LLMResponse(text="")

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
        self.calls.append({"model": model, "schema_name": schema_name, "prompt": prompt})
        return self.payloads.pop(0), LLMResponse(usage=TokenUsage(10, 5, 0, 15))

    async def chat_with_tools(self, *, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, temperature: float | None = None) -> LLMResponse:
        return LLMResponse(text="")

    async def health_check(self) -> bool:
        return True


CV_SAMPLE = """
Youssef Ben Ali - Final Year Software & AI Engineering Student (Tunis, Tunisia)
Education: Engineering Degree in Computer Science, INSAT (2021 - 2026)
Technical Skills: Python, FastAPI, PyTorch, Docker, Linux, Cybersecurity, OWASP
Professional Experience:
- Backend & Security Intern at CyberTunis (Summer 2025): Built FastAPI services and automated vulnerability scanning.
Academic Projects:
- MalDetect AI: Trained a PyTorch malware classifier on PE headers achieving 94% F1.
Theoretical Knowledge: Cryptography, Distributed Systems, Reinforcement Learning.
"""


def test_resume_intelligence_distinguishes_experience_projects_theory_and_drops_hallucinations(tmp_path: Path) -> None:
    provider = _StubProvider(
        [
            {
                "full_name": "Youssef Ben Ali",
                "headline": "Software & AI Engineering Student",
                "career_objectives": "Seeking a PFE internship in AI and Cybersecurity in Tunisia or France.",
                "education": [{"degree": "Engineering Degree", "institution": "INSAT", "field_of_study": "Computer Science", "start_date": "2021", "end_date": "2026", "details": ""}],
                "technical_skills": ["Docker", "Linux", "Quantum Blockchain"],
                "programming_languages": ["Python", "Rust"],
                "frameworks": ["FastAPI", "PyTorch", "Angular"],
                "ai_ml_experience": ["Trained PyTorch malware classifier (MalDetect AI)"],
                "cybersecurity_knowledge": ["OWASP", "Automated vulnerability scanning"],
                "professional_experience": [
                    {
                        "role": "Backend & Security Intern",
                        "company": "CyberTunis",
                        "location": "Tunis",
                        "start_date": "2025-06",
                        "end_date": "2025-08",
                        "responsibilities": ["Built FastAPI services"],
                        "technologies": ["FastAPI"],
                    }
                ],
                "academic_projects": [
                    {
                        "title": "MalDetect AI",
                        "context": "University project",
                        "description": "Malware classifier on PE headers",
                        "technologies": ["PyTorch"],
                        "outcomes": ["94% F1"],
                    }
                ],
                "theoretical_knowledge": ["Cryptography", "Distributed Systems", "Quantum Teleportation"],
                "certifications": [],
                "spoken_languages": ["Arabic", "French", "English"],
                "target_locations": ["Tunisia", "France"],
                "contacts": {"email": "youssef@example.tn", "phone": "", "location": "Tunis, Tunisia", "linkedin": "", "website": "", "current_company": "CyberTunis"},
            }
        ]
    )
    profile = asyncio.run(analyze_resume(provider, "gemini-2.5-flash", CV_SAMPLE))
    assert "Python" in profile.programming_languages
    assert "Rust" not in profile.programming_languages
    assert "Quantum Blockchain" not in profile.technical_skills
    assert "Angular" not in profile.frameworks
    assert "Quantum Teleportation" not in profile.theoretical_knowledge
    assert len(profile.professional_experience) == 1
    assert len(profile.academic_projects) == 1

    path = tmp_path / "profile.json"
    save_profile(path, profile)
    loaded = load_profile(path)
    assert loaded == profile


def test_job_matching_uses_deterministic_scoring_and_returns_exact_schema() -> None:
    profile = CandidateProfile(
        full_name="Youssef",
        programming_languages=["Python"],
        frameworks=["PyTorch", "FastAPI"],
        technical_skills=["Docker"],
        cybersecurity_knowledge=["OWASP"],
        professional_experience=[ExperienceItem(role="Backend Intern", company="CyberTunis", technologies=["FastAPI"])],
        academic_projects=[AcademicProject(title="MalDetect AI", description="PyTorch malware classifier", technologies=["PyTorch"])],
        target_locations=["Tunisia", "France"],
    )
    job = Job("https://example.com/pfe-ai", "SecurAI", "PFE AI & Security Engineer", "Paris, France", "https://example.com/pfe-ai", "https://example.com/pfe-ai", "Need Python, PyTorch, Docker, Kubernetes for PFE.", lexical=0.9)

    provider = _StubProvider(
        [
            {
                "required_skills": ["Python", "PyTorch", "Docker", "Kubernetes"],
                "preferred_skills": ["FastAPI", "OWASP"],
                "required_years": 0,
                "is_internship_or_pfe": True,
                "is_senior_role": False,
                "semantic_skill_matches": ["Python", "PyTorch", "Docker", "FastAPI", "OWASP"],
                "relevant_projects": ["MalDetect AI"],
                "role_alignment_fit": "strong",
                "experience_compatibility": "Strong match for PFE internship based on internship and academic ML project.",
                "explanation": "Matches 3 of 4 required skills and both preferred skills; located in France.",
                "application_strategy": "Highlight MalDetect AI and CyberTunis FastAPI security work; note Kubernetes willingness.",
            }
        ]
    )

    report = asyncio.run(evaluate_job(provider, "gemini-2.5-flash", profile, job))
    assert isinstance(report, MatchReport)
    assert set(report.model_dump().keys()) == {
        "match_score",
        "recommendation",
        "matching_skills",
        "missing_skills",
        "relevant_projects",
        "experience_compatibility",
        "explanation",
        "application_strategy",
    }
    # 3/4 required (33.75) + 2/2 preferred (15) + PFE exp (20) + France location (10) + strong role (9.65) = 88
    assert report.match_score == 88
    assert report.recommendation == "HIGH"
    assert "Kubernetes" in report.missing_skills
    assert "Python" in report.matching_skills
    assert score_to_five_scale(report.match_score) >= 4.5

    # Senior role mismatch lowers deterministic score cleanly
    low_score, _, _, _ = compute_deterministic_score(
        profile=profile,
        job=Job("u", "BigCo", "Staff Principal Architect", "New York, USA", "u", "u", "10+ years", lexical=0.2),
        required_skills=["Go", "Rust", "Terraform"],
        preferred_skills=["AWS"],
        semantic_matches=[],
        is_internship_or_pfe=False,
        is_senior_role=True,
        required_years=8,
        role_alignment_fit="weak",
    )
    assert low_score < 35


def test_discovery_dedup_expiration_prioritization_and_public_sources() -> None:
    assert is_permitted_public_url("https://www.linkedin.com/authwall") is False
    assert is_permitted_public_url("https://example.com/careers") is True
    assert is_opportunity_expired(expires_at="2020-01-01T00:00:00Z") is True
    assert is_opportunity_expired(description="This posting has expired.") is True

    dups = [
        DiscoveredOpportunity("AI PFE", "Acme", "Tunis, Tunisia", "https://jobs.lever.co/acme/1?utm_source=x", "https://jobs.lever.co/acme/1/apply", "lever", "u"),
        DiscoveredOpportunity("AI PFE", "Acme", "Tunis, Tunisia", "https://jobs.lever.co/acme/1/apply", "https://jobs.lever.co/acme/1/apply", "greenhouse", "u"),
        DiscoveredOpportunity("AI PFE", "Acme", "Tunis, Tunisia", "https://mirror.example.org/acme-ai-pfe", "https://mirror.example.org/apply", "arbeitnow", "u"),
        DiscoveredOpportunity("Cyber Intern", "Beta", "Paris, France", "https://example.com/beta/2", "https://example.com/beta/2", "company", "u"),
        DiscoveredOpportunity("Old Job", "Gamma", "Remote", "https://example.com/gamma/3", "https://example.com/gamma/3", "company", "u", is_expired=True),
    ]
    deduped = deduplicate_opportunities(dups)
    assert len(deduped) == 3

    prioritized = filter_and_prioritize(deduped, priority_locations=("Tunisia", "France", "Remote"))
    assert len(prioritized) == 2
    assert prioritized[0].location == "Tunis, Tunisia"
    assert prioritized[1].location == "Paris, France"


def test_public_discovery_connectors_with_mock_http() -> None:
    html_ld = """
    <html><head><script type="application/ld+json">
    {"@type":"JobPosting","title":"PFE Cyber Security","hiringOrganization":{"name":"SecTun"},"jobLocation":{"address":{"addressLocality":"Tunis","addressCountry":"TN"}},"datePosted":"2026-11-20","url":"https://sectun.example/jobs/pfe-1","description":"Stage PFE cybersecurity"}
    </script></head></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "boards-api.greenhouse.io" in url:
            return httpx.Response(200, json={"jobs": [{"title": "ML Intern", "absolute_url": "https://boards.greenhouse.io/x/jobs/1", "location": {"name": "Paris, France"}, "content": "<p>PyTorch</p>", "updated_at": "2026-11-25"}]})
        if "api.lever.co" in url:
            return httpx.Response(200, json=[{"text": "Backend Intern", "hostedUrl": "https://jobs.lever.co/x/2", "applyUrl": "https://jobs.lever.co/x/2/apply", "categories": {"location": "Remote"}, "descriptionPlain": "Python FastAPI"}])
        if "arbeitnow.com" in url:
            return httpx.Response(200, json={"data": [{"title": "AI Engineer", "company_name": "EuroAI", "location": "Lyon, France", "url": "https://arbeitnow.com/jobs/3", "description": "Python", "remote": False, "created_at": "2026-11-28"}]})
        return httpx.Response(200, text=html_ld)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    service = JobDiscoveryService(
        [
            GreenhouseBoardSource("x", http_client=http),
            LeverBoardSource("x", http_client=http),
            ArbeitnowPublicSource(max_pages=1, http_client=http),
            CompanyCareerPageSource(["https://sectun.example/careers"], http_client=http),
        ]
    )
    found = asyncio.run(service.discover())
    asyncio.run(http.aclose())
    assert len(found) == 4
    assert found[0].company == "SecTun"  # Tunisia ranked first!
    assert json.loads(json.dumps([f.to_job().title for f in found]))
