"""Tests for Phase 4: PDF/DOCX extraction, scanned PDF OCR fallback, PFE subject extraction, and CV matching."""

from __future__ import annotations

import asyncio
import zipfile
from pathlib import Path
from typing import Any

from pypdf import PdfWriter

from jobscrapper.document_processor import extract_document
from jobscrapper.llm_provider import LLMProvider, LLMResponse, TokenUsage
from jobscrapper.pfe_analysis import process_pfe_catalogue
from jobscrapper.resume_intelligence import AcademicProject, CandidateProfile
from jobscrapper.store import Store


class _StubPFEProvider(LLMProvider):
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
        self.calls.append({"schema_name": schema_name, "prompt": prompt, "parts": parts})
        return self.payloads.pop(0), LLMResponse(usage=TokenUsage(10, 5, 0, 15))

    async def chat_with_tools(self, *, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, temperature: float | None = None) -> LLMResponse:
        return LLMResponse(text="")

    async def health_check(self) -> bool:
        return True


def _make_docx(path: Path, pages: list[str]) -> None:
    body_parts = []
    for idx, text in enumerate(pages):
        body_parts.append(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>")
        if idx < len(pages) - 1:
            body_parts.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", xml)


def test_docx_extraction_splits_pages_and_extracts_pfe_with_dedup(tmp_path: Path) -> None:
    docx_path = tmp_path / "catalogue_pfe.docx"
    _make_docx(
        docx_path,
        [
            "PFE-01: AI Threat Detection at CyberTunisia (Tunis). Skills: Python, PyTorch, Docker. Apply to pfe@cybertunisia.tn before 2026-03-01.",
            "PFE-02: Java ERP Integration at LegacyCo (Sfax). Skills: Java, Spring, Oracle.",
        ],
    )

    profile = CandidateProfile(
        full_name="Youssef",
        programming_languages=["Python"],
        frameworks=["PyTorch"],
        technical_skills=["Docker"],
        academic_projects=[AcademicProject(title="MalDetect AI", description="PyTorch malware detection", technologies=["PyTorch"])],
        target_locations=["Tunisia"],
    )

    provider = _StubPFEProvider(
        [
            {
                "subjects": [
                    {
                        "title": "AI Threat Detection",
                        "company": "CyberTunisia",
                        "description": "Detect network threats using deep learning.",
                        "required_technologies": ["Python", "PyTorch", "Docker"],
                        "preferred_technologies": [],
                        "application_instructions": "Send CV with subject PFE-01",
                        "contact_email": "pfe@cybertunisia.tn",
                        "contact_info": "pfe@cybertunisia.tn",
                        "deadline": "2026-03-01",
                        "location": "Tunis, Tunisia",
                        "page_number": 1,
                    },
                    {
                        "title": "Java ERP Integration",
                        "company": "LegacyCo",
                        "description": "ERP modules in Java.",
                        "required_technologies": ["Java", "Spring", "Oracle"],
                        "preferred_technologies": [],
                        "application_instructions": "Apply online",
                        "contact_email": "",
                        "contact_info": "",
                        "deadline": "",
                        "location": "Sfax, Tunisia",
                        "page_number": 2,
                    },
                ]
            },
            {
                "semantic_skill_matches": ["Python", "PyTorch", "Docker"],
                "relevant_projects": ["MalDetect AI"],
                "why_interesting": "Direct AI + security match.",
                "recommended_strategy": "Highlight MalDetect AI in email.",
                "role_alignment_fit": "strong",
            },
            {
                "semantic_skill_matches": [],
                "relevant_projects": [],
                "why_interesting": "Backend enterprise exposure.",
                "recommended_strategy": "Not aligned with core stack.",
                "role_alignment_fit": "weak",
            },
        ]
    )

    store = Store(tmp_path / "jobs.db")
    try:
        doc1, reports1 = asyncio.run(process_pfe_catalogue(docx_path, provider=provider, model="gemini-2.5-flash", profile=profile, store=store))
        assert doc1 is not None
        assert len(doc1.pages) == 2
        assert len(reports1) == 2
        assert reports1[0].subject.title == "AI Threat Detection"
        assert reports1[0].subject.document_name == "catalogue_pfe.docx"
        assert reports1[0].subject.page_number == 1
        assert reports1[0].compatibility_score > reports1[1].compatibility_score
        assert reports1[1].subject.page_number == 2

        calls_after_first = len(provider.calls)
        # Reprocessing identical document uses cached subjects without new LLM calls
        _, reports2 = asyncio.run(process_pfe_catalogue(docx_path, provider=provider, model="gemini-2.5-flash", profile=profile, store=store))
        assert len(provider.calls) == calls_after_first
        assert [r.subject.title for r in reports2] == [r.subject.title for r in reports1]
    finally:
        store.close()


def test_scanned_pdf_triggers_ocr_fallback(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scanned_pfe.pdf"
    writer = PdfWriter()
    writer.add_blank_page(300, 300)
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    async def fake_ocr(data: bytes, mime: str, page_number: int) -> str:
        assert page_number == 1
        assert mime in ("image/png", "application/pdf")
        return "Scanned PFE Subject: LLM Security Assistant at TunAI (Tunis). Contact: hr@tunai.tn"

    doc = asyncio.run(extract_document(pdf_path, ocr_fn=fake_ocr))
    assert len(doc.pages) == 1
    assert doc.pages[0].used_ocr is True
    assert "LLM Security Assistant" in doc.pages[0].text
