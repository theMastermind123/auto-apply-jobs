"""AI Application Assistant supporting Assisted (approval-first) and configured Automatic modes."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from jobscrapper.config import AutoApplyPolicy, Config, dry_run
from jobscrapper.database import Job
from jobscrapper.gmail_client import EmailAttachment, GmailClient, generate_application_email
from jobscrapper.job_matching import MatchReport, evaluate_job
from jobscrapper.llm_provider import LLMProvider
from jobscrapper.pfe_analysis import PFEAnalysisReport, PFESubject
from jobscrapper.resume_intelligence import CandidateProfile
from jobscrapper.store import ApplicationRecord, Store, safe_name

logger = logging.getLogger("jobscrapper.applications")


class ApplicationError(Exception):
    """Base error for application preparation and submission."""


class DuplicateApplicationError(ApplicationError):
    """Raised when an application for the same opportunity/company+position has already been sent."""


class ApprovalRequiredError(ApplicationError):
    """Raised when attempting to dispatch in assisted mode without explicit approval."""


@dataclass(frozen=True)
class PreparedApplication:
    """Complete, reviewable application package ready for user approval or policy-gated dispatch."""

    application_id: str
    opportunity_id: str
    opportunity_type: str  # job | pfe
    company: str
    position: str
    source: str
    method: str  # gmail | browser
    recipient: str
    cv_path: Path
    cover_letter_path: Path | None = None
    email_subject: str = ""
    email_body: str = ""
    cover_letter_text: str = ""
    match_score: int = 0
    relevant_projects: list[str] = field(default_factory=list)
    strategy: str = ""
    documents: list[str] = field(default_factory=list)
    gmail_draft_id: str = ""
    status: str = "Prepared"


def make_application_id(opportunity_id: str, method: str) -> str:
    digest = hashlib.sha256(f"{method}:{opportunity_id}".encode()).hexdigest()[:16]
    return f"app:{digest}"


def select_best_cv(config: Config, title: str, description: str = "") -> Path:
    """Choose the most relevant CV file in `data/cvs/`, falling back to `original-cv.*`."""
    cvs_dir = config.data_dir / "cvs"
    if not cvs_dir.is_dir():
        raise ApplicationError("No CV found in workspace; upload your resume first.")
    candidates = [
        p for p in sorted(cvs_dir.iterdir())
        if p.is_file() and p.suffix.lower() in (".pdf", ".docx", ".txt", ".md") and not p.name.startswith("cv-name")
    ]
    if not candidates:
        raise ApplicationError("No CV file stored; upload your resume first.")

    text = f"{title} {description}".lower()
    best_path = next((p for p in candidates if p.stem == "original-cv"), candidates[0])
    best_hits = -1
    for candidate in candidates:
        if candidate.stem == "original-cv":
            continue
        words = [w for w in re.split(r"[^a-z0-9]+", candidate.stem.lower()) if len(w) >= 3]
        hits = sum(1 for w in words if w in text)
        if hits > best_hits:
            best_hits = hits
            best_path = candidate
    return best_path


def can_auto_submit(
    *,
    policy: AutoApplyPolicy,
    match_score: int,
    method: str,
    store: Store,
) -> tuple[bool, str]:
    """Check all explicit safety criteria before permitting automatic submission."""
    if dry_run():
        return False, "Dry-run mode is active."
    if not policy.enabled:
        return False, "Automatic mode is disabled (assisted mode active)."
    if method not in policy.allowed_methods:
        return False, f"Method {method!r} is not allowed in auto-apply policy."
    if match_score < policy.min_match_score:
        return False, f"Match score {match_score} is below auto threshold {policy.min_match_score}."
    today_count = store.daily_auto_applications_count()
    if today_count >= policy.daily_limit:
        return False, f"Daily auto-apply limit ({policy.daily_limit}) reached."
    return True, "Eligible for automatic submission."


class ApplicationAssistant:
    """Coordinates preparation, review, Gmail/browser submission, and centralized tracking."""

    def __init__(
        self,
        *,
        config: Config,
        store: Store,
        provider: LLMProvider,
        gmail: GmailClient | None = None,
        browser_apply_fn: Callable[[Job], Awaitable[Any]] | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.provider = provider
        self.gmail = gmail
        self.browser_apply_fn = browser_apply_fn

    async def prepare_job_application(
        self,
        *,
        profile: CandidateProfile,
        job: Job,
        match_report: MatchReport | None = None,
        recipient_email: str = "",
        source: str = "job_board",
        include_cover_letter: bool = True,
        create_gmail_draft: bool = False,
    ) -> PreparedApplication:
        if self.store.has_submitted_application(job.id, job.company, job.title):
            raise DuplicateApplicationError(f"Already applied to {job.title} at {job.company}.")

        if match_report is None:
            match_report = await evaluate_job(
                self.provider,
                self.config.llm_settings().decision_model,
                profile,
                job,
                priority_locations=self.config.filters.priority_locations,
            )
        self.store.save_match_report(job.id, match_report)

        method = "gmail" if recipient_email.strip() else "browser"
        return await self._prepare_common(
            opportunity_id=job.id,
            opportunity_type="job",
            company=job.company,
            position=job.title,
            description=job.description,
            source=source,
            method=method,
            recipient=recipient_email.strip(),
            instructions="",
            relevant_projects=match_report.relevant_projects,
            match_score=match_report.match_score,
            strategy=match_report.application_strategy,
            profile=profile,
            include_cover_letter=include_cover_letter,
            create_gmail_draft=create_gmail_draft,
        )

    async def prepare_pfe_application(
        self,
        *,
        profile: CandidateProfile,
        subject: PFESubject,
        report: PFEAnalysisReport | None = None,
        recipient_email: str = "",
        include_cover_letter: bool = True,
        create_gmail_draft: bool = False,
    ) -> PreparedApplication:
        if self.store.has_submitted_application(subject.subject_id, subject.company, subject.title):
            raise DuplicateApplicationError(f"Already applied to PFE {subject.title} at {subject.company}.")

        recipient = recipient_email.strip() or subject.contact_email.strip()
        method = "gmail" if recipient else "browser"
        score = report.compatibility_score if report else 0
        projects = report.relevant_projects if report else []
        strategy = report.recommended_strategy if report else ""

        return await self._prepare_common(
            opportunity_id=subject.subject_id,
            opportunity_type="pfe",
            company=subject.company,
            position=subject.title,
            description=subject.description,
            source=f"{subject.document_name}#page={subject.page_number}",
            method=method,
            recipient=recipient,
            instructions=subject.application_instructions,
            relevant_projects=projects,
            match_score=score,
            strategy=strategy,
            profile=profile,
            include_cover_letter=include_cover_letter,
            create_gmail_draft=create_gmail_draft,
        )

    async def _prepare_common(
        self,
        *,
        opportunity_id: str,
        opportunity_type: str,
        company: str,
        position: str,
        description: str,
        source: str,
        method: str,
        recipient: str,
        instructions: str,
        relevant_projects: list[str],
        match_score: int,
        strategy: str,
        profile: CandidateProfile,
        include_cover_letter: bool,
        create_gmail_draft: bool,
    ) -> PreparedApplication:
        app_id = make_application_id(opportunity_id, method)
        cv_path = select_best_cv(self.config, position, description)
        generated = await generate_application_email(
            self.provider,
            self.config.llm_settings().model,
            profile,
            company=company,
            position=position,
            description=description,
            application_instructions=instructions,
            relevant_projects=relevant_projects,
            include_cover_letter=include_cover_letter,
        )

        cover_path: Path | None = None
        docs = [cv_path.name]
        if include_cover_letter and generated.cover_letter:
            cl_dir = self.config.data_dir / "cover_letters"
            cl_dir.mkdir(parents=True, exist_ok=True)
            cover_path = cl_dir / f"{safe_name(app_id)}.txt"
            cover_path.write_text(generated.cover_letter, encoding="utf-8")
            docs.append(cover_path.name)

        draft_id = ""
        if create_gmail_draft and method == "gmail" and self.gmail is not None and recipient:
            attachments = [EmailAttachment(cv_path)]
            if cover_path is not None:
                attachments.append(EmailAttachment(cover_path))
            draft = self.gmail.create_draft(
                to=recipient,
                subject=generated.subject,
                body=generated.body,
                attachments=attachments,
            )
            draft_id = draft.get("draft_id", "")

        self.store.upsert_application(
            ApplicationRecord(
                application_id=app_id,
                opportunity_id=opportunity_id,
                opportunity_type=opportunity_type,
                company=company,
                position=position,
                source=source,
                application_date="",
                application_method=method,
                email_recipient=recipient,
                documents_submitted=", ".join(docs),
                status="Prepared",
                gmail_draft_id=draft_id,
                notes=strategy,
            )
        )

        return PreparedApplication(
            application_id=app_id,
            opportunity_id=opportunity_id,
            opportunity_type=opportunity_type,
            company=company,
            position=position,
            source=source,
            method=method,
            recipient=recipient,
            cv_path=cv_path,
            cover_letter_path=cover_path,
            email_subject=generated.subject,
            email_body=generated.body,
            cover_letter_text=generated.cover_letter,
            match_score=match_score,
            relevant_projects=relevant_projects,
            strategy=strategy,
            documents=docs,
            gmail_draft_id=draft_id,
            status="Prepared",
        )

    async def submit_prepared(
        self,
        prepared: PreparedApplication,
        *,
        approved: bool = False,
        job: Job | None = None,
        follow_up_days: int = 7,
    ) -> ApplicationRecord:
        """Dispatch a prepared application via Gmail or browser after explicit approval or auto-policy check."""
        if self.store.has_submitted_application(prepared.opportunity_id, prepared.company, prepared.position):
            raise DuplicateApplicationError(f"Duplicate application prevented for {prepared.position} at {prepared.company}.")

        policy = self.config.auto_apply_policy()
        auto_ok, reason = can_auto_submit(policy=policy, match_score=prepared.match_score, method=prepared.method, store=self.store)
        is_auto = False

        if not approved:
            if not auto_ok:
                raise ApprovalRequiredError(f"Approval required before sending ({reason}).")
            is_auto = True

        if dry_run():
            record = ApplicationRecord(
                application_id=prepared.application_id,
                opportunity_id=prepared.opportunity_id,
                opportunity_type=prepared.opportunity_type,
                company=prepared.company,
                position=prepared.position,
                source=prepared.source,
                application_date="",
                application_method=prepared.method,
                email_recipient=prepared.recipient,
                documents_submitted=", ".join(prepared.documents),
                status="Prepared",
                gmail_draft_id=prepared.gmail_draft_id,
                is_auto=is_auto,
                notes="Dry run: prepared without sending.",
            )
            self.store.upsert_application(record)
            return record

        now = datetime.now(UTC)
        follow_up = (now + timedelta(days=follow_up_days)).date().isoformat()
        thread_id = ""
        final_status = "Sent"

        if prepared.method == "gmail":
            if self.gmail is None:
                raise ApplicationError("Gmail client is not configured for email submission.")
            if not prepared.recipient:
                raise ApplicationError("Missing recipient email address.")
            if prepared.gmail_draft_id:
                res = self.gmail.send_draft(prepared.gmail_draft_id, approved=True)
            else:
                attachments = [EmailAttachment(prepared.cv_path)]
                if prepared.cover_letter_path is not None:
                    attachments.append(EmailAttachment(prepared.cover_letter_path))
                res = self.gmail.send_email(
                    to=prepared.recipient,
                    subject=prepared.email_subject,
                    body=prepared.email_body,
                    attachments=attachments,
                    approved=True,
                )
            thread_id = res.get("thread_id", "")
        elif prepared.method == "browser":
            if self.browser_apply_fn is None or job is None:
                raise ApplicationError("Browser application runner or job object missing.")
            outcome = await self.browser_apply_fn(job)
            if getattr(outcome, "status", "") not in ("submitted", "unconfirmed"):
                final_status = "Prepared"
        else:
            raise ApplicationError(f"Unsupported application method: {prepared.method!r}")

        record = ApplicationRecord(
            application_id=prepared.application_id,
            opportunity_id=prepared.opportunity_id,
            opportunity_type=prepared.opportunity_type,
            company=prepared.company,
            position=prepared.position,
            source=prepared.source,
            application_date=now.isoformat(timespec="seconds") if final_status == "Sent" else "",
            application_method=prepared.method,
            email_recipient=prepared.recipient,
            documents_submitted=", ".join(prepared.documents),
            status=final_status,
            follow_up_date=follow_up if final_status == "Sent" else "",
            gmail_thread_id=thread_id,
            gmail_draft_id=prepared.gmail_draft_id,
            is_auto=is_auto,
            notes=prepared.strategy,
        )
        self.store.upsert_application(record)
        logger.info("Submitted application id=%s method=%s status=%s auto=%s", record.application_id, record.application_method, record.status, record.is_auto)
        return record
