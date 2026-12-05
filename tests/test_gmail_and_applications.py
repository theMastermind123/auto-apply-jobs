"""Tests for Gmail OAuth2, email drafting/sending, response tracking, and the AI Application Assistant."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from google.oauth2.credentials import Credentials

from jobscrapper.application_manager import (
    ApplicationAssistant,
    ApprovalRequiredError,
    DuplicateApplicationError,
    can_auto_submit,
    select_best_cv,
)
from jobscrapper.cli import main as cli_main
from jobscrapper.config import GmailSettings, load_config
from jobscrapper.gmail_client import (
    GmailApprovalError,
    GmailClient,
    build_mime_message,
    load_sealed_credentials,
    save_sealed_credentials,
)
from jobscrapper.llm_provider import LLMProvider, LLMResponse, TokenUsage
from jobscrapper.pfe_analysis import PFEAnalysisReport, PFESubject
from jobscrapper.resume_intelligence import AcademicProject, CandidateProfile, ContactInfo
from jobscrapper.store import TRACKING_STATUSES, ApplicationRecord, Store


class _StubAppProvider(LLMProvider):
    provider_name = "stub"

    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        super().__init__()
        self.payloads = list(payloads)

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
        return self.payloads.pop(0), LLMResponse(usage=TokenUsage(10, 5, 0, 15))

    async def chat_with_tools(self, *, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, temperature: float | None = None) -> LLMResponse:
        return LLMResponse(text="")

    async def health_check(self) -> bool:
        return True


class _FakeGmailResource:
    def __init__(self, parent: _FakeGmailService, kind: str) -> None:
        self.parent = parent
        self.kind = kind

    def list(self, **kwargs: Any) -> Any:
        return _Exec(lambda: {"messages": [{"id": m["id"]} for m in self.parent.inbox]})

    def get(self, **kwargs: Any) -> Any:
        msg_id = kwargs["id"]
        return _Exec(lambda: next(m for m in self.parent.inbox if m["id"] == msg_id))

    def create(self, **kwargs: Any) -> Any:
        def _do() -> dict[str, Any]:
            self.parent.created_drafts.append(kwargs)
            return {"id": "draft_123", "message": {"threadId": "thr_123"}}

        return _Exec(_do)

    def send(self, **kwargs: Any) -> Any:
        def _do() -> dict[str, Any]:
            self.parent.sent.append((self.kind, kwargs))
            return {"id": "msg_999", "threadId": "thr_123"}

        return _Exec(_do)


class _Exec:
    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def execute(self) -> Any:
        return self.fn()


class _FakeGmailService:
    def __init__(self, inbox: list[dict[str, Any]] | None = None) -> None:
        self.inbox = inbox or []
        self.created_drafts: list[dict[str, Any]] = []
        self.sent: list[tuple[str, dict[str, Any]]] = []

    def users(self) -> Any:
        svc = self

        class _Users:
            def messages(self) -> _FakeGmailResource:
                return _FakeGmailResource(svc, "messages")

            def drafts(self) -> _FakeGmailResource:
                return _FakeGmailResource(svc, "drafts")

        return _Users()


def test_gmail_oauth_token_sealed_at_rest_and_never_plaintext(tmp_path: Path) -> None:
    token_file = tmp_path / "gmail_token.enc"
    key_file = tmp_path / "secret.key"
    creds = Credentials(
        token="ya29.secret-access-token",
        refresh_token="1//secret-refresh-token",
        token_uri="https://oauth2.googleapis.com/token",
        client_id="client-id",
        client_secret="client-secret",
        scopes=["https://www.googleapis.com/auth/gmail.readonly"],
    )
    save_sealed_credentials(token_file, key_file, creds)
    raw_disk = token_file.read_text(encoding="utf-8")
    assert raw_disk.startswith("sealed:")
    assert "secret-access-token" not in raw_disk
    assert "secret-refresh-token" not in raw_disk
    loaded = load_sealed_credentials(token_file, key_file)
    assert loaded is not None
    assert loaded.token == "ya29.secret-access-token"
    assert loaded.refresh_token == "1//secret-refresh-token"

    client = GmailClient(GmailSettings("cid", "csec", token_file), key_file, credentials=loaded)
    assert client.is_connected() is True


def test_gmail_draft_approval_guard_dry_run_and_response_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cv_dir = tmp_path / "data" / "cvs"
    cv_dir.mkdir(parents=True)
    (cv_dir / "original-cv.pdf").write_bytes(b"%PDF-1.4\n%fake")
    (cv_dir / "cv_ai_security.pdf").write_bytes(b"%PDF-1.4\n%ai")

    cfg = load_config(tmp_path)
    assert select_best_cv(cfg, "AI Security PFE", "PyTorch").name == "cv_ai_security.pdf"

    profile = CandidateProfile(
        full_name="Youssef",
        programming_languages=["Python"],
        frameworks=["PyTorch"],
        academic_projects=[AcademicProject(title="MalDetect AI", technologies=["PyTorch"])],
        contacts=ContactInfo(email="youssef@example.tn", location="Tunis"),
    )
    subj = PFESubject(
        subject_id="pfe:abc123",
        title="AI Threat Detection PFE",
        company="CyberTunisia",
        description="Deep learning intrusion detection",
        required_technologies=["Python", "PyTorch"],
        contact_email="hr@cybertunisia.tn",
        document_name="cat.pdf",
        page_number=2,
    )
    rep = PFEAnalysisReport(subject=subj, compatibility_score=91, recommendation="HIGH", relevant_projects=["MalDetect AI"])

    fake_gmail_api = _FakeGmailService(
        inbox=[
            {
                "id": "m1",
                "threadId": "thr_123",
                "snippet": "We would like to invite you for an interview next Tuesday.",
                "payload": {
                    "headers": [
                        {"name": "From", "value": "Recruiter <hr@cybertunisia.tn>"},
                        {"name": "To", "value": "youssef@example.tn"},
                        {"name": "Subject", "value": "Re: Candidature PFE AI Threat Detection"},
                        {"name": "Date", "value": "Mon, 1 Dec 2026 10:00:00 +0100"},
                    ],
                    "mimeType": "text/plain",
                    "body": {"data": base64.urlsafe_b64encode(b"Bonjour, votre profil est retenu pour un entretien.").decode("ascii")},
                },
            }
        ]
    )
    gmail = GmailClient(cfg.gmail_settings(), cfg.store_file.with_name("secret.key"), service=fake_gmail_api)
    contacts = gmail.identify_recruitment_contacts()
    assert len(contacts) == 1 and contacts[0].email == "hr@cybertunisia.tn"

    provider = _StubAppProvider(
        [
            {"subject": "Candidature PFE - AI Threat Detection", "body": "Bonjour, je candidate au sujet PFE.", "cover_letter": "Lettre de motivation"},
            {"status": "Interview", "summary": "Interview invitation received"},
        ]
    )

    store = Store(cfg.store_file)
    try:
        assistant = ApplicationAssistant(config=cfg, store=store, provider=provider, gmail=gmail)
        prepared = asyncio.run(assistant.prepare_pfe_application(profile=profile, subject=subj, report=rep, create_gmail_draft=True))
        assert prepared.gmail_draft_id == "draft_123"
        assert len(fake_gmail_api.created_drafts) == 1

        # Assisted mode blocks unapproved send
        with pytest.raises(ApprovalRequiredError):
            asyncio.run(assistant.submit_prepared(prepared, approved=False))

        # GmailClient directly blocks unapproved send
        with pytest.raises(GmailApprovalError):
            gmail.send_draft("draft_123", approved=False)

        # Dry run prevents actual send even if approved=True
        monkeypatch.setenv("AIHAWK_DRY_RUN", "1")
        dry_rec = asyncio.run(assistant.submit_prepared(prepared, approved=True))
        assert dry_rec.status == "Prepared"
        assert fake_gmail_api.sent == []

        # Approved real send works and blocks subsequent duplicate application
        monkeypatch.delenv("AIHAWK_DRY_RUN", raising=False)
        sent_rec = asyncio.run(assistant.submit_prepared(prepared, approved=True))
        assert sent_rec.status == "Sent"
        assert len(fake_gmail_api.sent) == 1

        with pytest.raises(DuplicateApplicationError):
            asyncio.run(assistant.prepare_pfe_application(profile=profile, subject=subj, report=rep))

        # Monitor responses via Gmail and update status to Interview
        updates = asyncio.run(gmail.sync_application_responses(store, provider=provider, model="gemini-2.5-flash"))
        assert len(updates) == 1
        assert updates[0][1] == "Interview"
        tracked = store.list_applications(status="Interview")
        assert len(tracked) == 1 and "entretien" in tracked[0].response_received.lower() or "interview" in tracked[0].response_received.lower()
    finally:
        store.close()


def test_auto_apply_policy_and_all_tracking_statuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIHAWK_AUTO_APPLY", "1")
    monkeypatch.setenv("AIHAWK_AUTO_MIN_SCORE", "85")
    monkeypatch.setenv("AIHAWK_AUTO_DAILY_LIMIT", "1")
    cfg = load_config(tmp_path)
    store = Store(cfg.store_file)
    try:
        ok, _ = can_auto_submit(policy=cfg.auto_apply_policy(), match_score=90, method="gmail", store=store)
        assert ok is True
        too_low, _ = can_auto_submit(policy=cfg.auto_apply_policy(), match_score=70, method="gmail", store=store)
        assert too_low is False

        for idx, status in enumerate(TRACKING_STATUSES):
            store.upsert_application(
                ApplicationRecord(
                    application_id=f"app:{idx}",
                    opportunity_id=f"opp:{idx}",
                    opportunity_type="job",
                    company="TestCo",
                    position=f"Role {idx}",
                    source="test",
                    application_date="2026-12-01T10:00:00",
                    application_method="gmail",
                    status=status,
                    is_auto=(idx == 0),
                )
            )
        assert len(store.list_applications()) == len(TRACKING_STATUSES)
        capped, _ = can_auto_submit(policy=cfg.auto_apply_policy(), match_score=95, method="gmail", store=store)
        assert capped is False
    finally:
        store.close()


def test_build_mime_message_and_cli_commands(tmp_path: Path) -> None:
    att = tmp_path / "cv.txt"
    att.write_text("My CV", encoding="utf-8")
    built = build_mime_message(to="hr@example.com", subject="Hello", body="Body", attachments=[])
    assert json.loads(json.dumps(built))["raw"]

    runner = CliRunner()
    res_help = runner.invoke(cli_main, ["--help"])
    assert res_help.exit_code == 0 and "pfe" in res_help.output and "track" in res_help.output
    res_track = runner.invoke(cli_main, ["track", "--workspace", str(tmp_path)])
    assert res_track.exit_code == 0
    res_bad = runner.invoke(cli_main, ["--auto-submit"])
    assert res_bad.exit_code != 0 and "No such option" in res_bad.output
