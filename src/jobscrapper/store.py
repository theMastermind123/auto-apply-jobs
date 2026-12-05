"""What AIHawk knows about each job, and the person's answers, in one SQLite file of the workspace."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jobscrapper.database import Job, posting_keys
from jobscrapper.secret import is_sealed, seal, unseal

logger = logging.getLogger("jobscrapper.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    company TEXT NOT NULL,
    title TEXT NOT NULL,
    location TEXT NOT NULL,
    url TEXT NOT NULL,
    apply_url TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'new',
    score REAL,
    lexical REAL NOT NULL DEFAULT 0,
    note TEXT,
    sent_at TEXT,
    final_url TEXT,
    verdict TEXT,
    verdict_evidence TEXT,
    page_text TEXT,
    screenshot TEXT,
    first_seen TEXT NOT NULL,
    updated TEXT NOT NULL,
    cost REAL,
    reason TEXT
)
"""

# The one password AIHawk makes for the job sites that need an account. Kept sealed: encrypted in the store with a key in
# its own file beside it, and opened only when an answer is read.
ACCOUNT_PASSWORD = "account_password"
SECRET_ANSWERS = frozenset({ACCOUNT_PASSWORD})
# Answers AIHawk keeps for itself: the person is never shown or counted them with their own.
OWN_ANSWERS = frozenset({ACCOUNT_PASSWORD, "mail_provider"})

ACCOUNTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    host TEXT PRIMARY KEY,
    email TEXT NOT NULL,
    made_at TEXT NOT NULL
)
"""

ANSWERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    name TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    source TEXT NOT NULL,
    updated TEXT NOT NULL
)
"""

PFE_DOCUMENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS pfe_documents (
    sha256 TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    processed_at TEXT NOT NULL
)
"""

PFE_SUBJECTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS pfe_subjects (
    subject_id TEXT PRIMARY KEY,
    document_sha256 TEXT NOT NULL,
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    company TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    required_technologies_json TEXT NOT NULL,
    application_instructions TEXT NOT NULL,
    contact_email TEXT NOT NULL,
    contact_info TEXT NOT NULL,
    deadline TEXT NOT NULL,
    location TEXT NOT NULL,
    compatibility_score INTEGER NOT NULL DEFAULT 0,
    recommendation TEXT NOT NULL DEFAULT 'LOW',
    report_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Discovered',
    created_at TEXT NOT NULL
)
"""

APPLICATIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    application_id TEXT PRIMARY KEY,
    opportunity_id TEXT NOT NULL,
    opportunity_type TEXT NOT NULL DEFAULT 'job',
    company TEXT NOT NULL,
    position TEXT NOT NULL,
    source TEXT NOT NULL,
    application_date TEXT NOT NULL,
    application_method TEXT NOT NULL,
    email_recipient TEXT NOT NULL DEFAULT '',
    documents_submitted TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'Discovered',
    response_received TEXT NOT NULL DEFAULT '',
    follow_up_date TEXT NOT NULL DEFAULT '',
    gmail_thread_id TEXT NOT NULL DEFAULT '',
    gmail_draft_id TEXT NOT NULL DEFAULT '',
    is_auto INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
)
"""

TRACKING_STATUSES = (
    "Discovered",
    "Shortlisted",
    "Selected",
    "Prepared",
    "Sent",
    "Under review",
    "Interview",
    "Accepted",
    "Rejected",
)
ASSISTANT_SCHEMA_VERSION = 6

# new -> scored -> refused | blocked | failed | submitted | unconfirmed, or new -> passed_over when Jev gave no answer.
# shortlisted is a status an older store may still hold, for a job waiting to be scored: see JEV_ONLY.
SUBMITTED = ("submitted", "unconfirmed")
# How far along a job is, for keeping one of two rows that turn out to be the same posting: a sent one is never lost.
PROGRESS = ("new", "passed_over", "shortlisted", "scored", "failed", "blocked", "refused", "unconfirmed", "submitted")
# The store's ids follow key.sql; 2 is the key that knows a Workday or SmartRecruiters posting under any of its links.
KEY_VERSION = 2
# 3: Jev alone scores; the jobs an older store left waiting or passed over, with no score, are new again.
JEV_ONLY = 3
# 4: a job's id is its address, as the database's since 2026-11-09, and its key is kept beside it: the same posting under
# another of its links is known by the key, and never comes back as new, to be sent twice.
URL_IDS = 4
# 5: a round whose request got no answer used to set its jobs aside for good; those with no score are read again.
RETRY_SET_ASIDE = 5
# The jobs the person sees as tried, and what each status says in plain words.
# The sign each tried job has in the list: sent, sent but not confirmed, not sent.
SENT_MARKS = {"submitted": "✓", "unconfirmed": "?", "refused": "✗", "blocked": "✗", "failed": "✗"}
SENT_WORDS = {
    "submitted": "sent and confirmed",
    "unconfirmed": "sent, not confirmed",
    "refused": "refused by the form",
    "blocked": "blocked",
    "failed": "failed",
}
LEXICAL_SHARE = 0.5
# A spreadsheet runs a cell that starts like a formula; such a cell is written as text.
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
COLUMNS = ("When", "Company", "Role", "Status", "What the page said", "Posting", "Final address", "Screenshot", "What was filled", "Page text")


@dataclass(frozen=True)
class Proof:
    """What the page said after the click. Blank for a job that was not clicked."""

    at: str = ""
    url: str = ""
    verdict: str = ""
    evidence: str = ""
    text: str = ""
    screenshot: str = ""


@dataclass(frozen=True)
class Sent:
    """A job that was tried: when, its status and reason, and what the page said."""

    job: Job
    status: str
    note: str
    when: str
    proof: Proof
    cost: float | None = None
    # Why it was not sent, in one word: see apply.py.
    reason: str = ""


@dataclass(frozen=True)
class Stored:
    job: Job
    status: str
    score: float | None
    note: str | None


@dataclass(frozen=True)
class ApplicationRecord:
    """Centralized recruitment application record across browser and Gmail channels."""

    application_id: str
    opportunity_id: str
    opportunity_type: str  # job | pfe
    company: str
    position: str
    source: str
    application_date: str
    application_method: str  # gmail | browser
    email_recipient: str = ""
    documents_submitted: str = ""
    status: str = "Discovered"
    response_received: str = ""
    follow_up_date: str = ""
    gmail_thread_id: str = ""
    gmail_draft_id: str = ""
    is_auto: bool = False
    notes: str = ""
    updated_at: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def safe_name(text: str) -> str:
    """A job's id as a file name."""
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:120]


def sent_word(item: Sent) -> str:
    return SENT_WORDS.get(item.status, item.status)


def said(item: Sent) -> str:
    """What the page said, or the reason the job was not sent."""
    return item.proof.evidence or item.note


def inert(cell: str) -> str:
    return "'" + cell if cell.startswith(FORMULA_START) else cell


def write_applied(path: Path, sent: list[Sent]) -> None:
    """applied.csv, written whole beside itself and renamed over the old one, so it is never half written."""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(COLUMNS)
        for item in sent:
            cells = (item.when, item.job.company, item.job.title, sent_word(item), said(item), item.job.url, item.proof.url, item.proof.screenshot, item.note, item.proof.text)
            writer.writerow(inert(cell) for cell in cells)
    os.replace(temp, path)


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._key_file = path.with_name("secret.key")
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.execute(SCHEMA)
        self._db.execute(ANSWERS_SCHEMA)
        self._db.execute(ACCOUNTS_SCHEMA)
        self._db.execute(PFE_DOCUMENTS_SCHEMA)
        self._db.execute(PFE_SUBJECTS_SCHEMA)
        self._db.execute(APPLICATIONS_SCHEMA)
        # A store from before the cost was kept gets the column; the rows keep their nulls.
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(jobs)")}
        for col_name, col_type in (
            ("cost", "REAL"),
            ("key", "TEXT"),
            ("reason", "TEXT"),
            ("source", "TEXT"),
            ("published_at", "TEXT"),
            ("match_score_100", "INTEGER"),
            ("match_report_json", "TEXT"),
        ):
            if col_name not in columns:
                self._db.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")
                self._db.commit()
        self._db.execute("CREATE INDEX IF NOT EXISTS jobs_key ON jobs (key)")
        self._db.execute("CREATE INDEX IF NOT EXISTS apps_opp ON applications (opportunity_id)")
        if self._db.execute("PRAGMA user_version").fetchone()[0] < KEY_VERSION:
            self._rekey()
        if self._db.execute("PRAGMA user_version").fetchone()[0] < JEV_ONLY:
            # Jobs waiting or passed over that were never scored: Jev reads them again.
            self._db.execute("UPDATE jobs SET status = 'new' WHERE status IN ('shortlisted', 'passed_over') AND score IS NULL")
            self._db.execute(f"PRAGMA user_version = {JEV_ONLY}")
            self._db.commit()
        if self._db.execute("PRAGMA user_version").fetchone()[0] < URL_IDS:
            self._by_address()
        if self._db.execute("PRAGMA user_version").fetchone()[0] < RETRY_SET_ASIDE:
            self._db.execute("UPDATE jobs SET status = 'new' WHERE status = 'passed_over' AND score IS NULL")
            self._db.execute(f"PRAGMA user_version = {RETRY_SET_ASIDE}")
            self._db.commit()
        if self._db.execute("PRAGMA user_version").fetchone()[0] < ASSISTANT_SCHEMA_VERSION:
            self._db.execute(f"PRAGMA user_version = {ASSISTANT_SCHEMA_VERSION}")
            self._db.commit()

    def _by_address(self) -> None:
        """Each job under its address, its key kept beside it. Two jobs with one address are one row, the one furthest along."""
        rows = self._db.execute("SELECT id, url, status, score FROM jobs").fetchall()
        rows.sort(key=lambda row: (PROGRESS.index(row[2]) if row[2] in PROGRESS else 0, row[3] or 0.0), reverse=True)
        self._db.execute("UPDATE jobs SET key = id WHERE key IS NULL")
        taken: set[str] = set()
        for job_id, url, _, _ in rows:
            if url in taken:
                self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
                continue
            taken.add(url)
            if job_id != url:
                self._db.execute("DELETE FROM jobs WHERE id = ?", (url,))
                self._db.execute("UPDATE jobs SET id = ? WHERE id = ?", (url, job_id))
        self._db.execute(f"PRAGMA user_version = {URL_IDS}")
        self._db.commit()

    def _rekey(self) -> None:
        """The jobs stored before a key changed, under the key their link has now. Two that turn out to be one posting are
        one row, the one furthest along: a job sent under one link must not come back as new under the other, and be
        sent twice. Only Workday and SmartRecruiters links changed; the others keep their ids."""
        rows = self._db.execute("SELECT id, url, status, score FROM jobs").fetchall()
        moved: dict[str, list[tuple[str, str, float | None]]] = {}
        for (job_id, _, status, score), key in zip(rows, posting_keys([url for _, url, _, _ in rows]), strict=True):
            if key != job_id and key.startswith(("workday:", "smartrecruiters:")):
                moved.setdefault(key, []).append((job_id, status, score))
        for key, olds in moved.items():
            if self._db.execute("SELECT 1 FROM jobs WHERE id = ?", (key,)).fetchone():
                olds.append((key, *self._db.execute("SELECT status, score FROM jobs WHERE id = ?", (key,)).fetchone()))
            olds.sort(key=lambda old: (PROGRESS.index(old[1]) if old[1] in PROGRESS else 0, old[2] or 0.0), reverse=True)
            kept, *gone = olds
            self._db.executemany("DELETE FROM jobs WHERE id = ?", [(old[0],) for old in gone])
            self._db.execute("UPDATE jobs SET id = ? WHERE id = ?", (key, kept[0]))
        self._db.execute(f"PRAGMA user_version = {KEY_VERSION}")
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def add(self, job: Job) -> bool:
        """Record a job seen in a search; True when it is new. A known job keeps its status and score."""
        return self.add_all([job]) == 1

    def add_all(self, jobs: list[Job]) -> int:
        """Record the jobs a search found; how many are new. A known job keeps its status and score, and so does one
        known under another of its links: the same key is the same posting, and is not added again."""
        now = _now()
        new = 0
        for job, key in zip(jobs, posting_keys([job.url for job in jobs]), strict=True):
            # Only a link has a key worth comparing: another address entirely is another job.
            known = "SELECT 1 FROM jobs WHERE id = ? OR (key = ? AND url LIKE 'http%')" if job.url.startswith("http") else "SELECT 1 FROM jobs WHERE id = ?"
            if self._db.execute(known, (job.id, key) if job.url.startswith("http") else (job.id,)).fetchone():
                continue
            self._db.execute(
                "INSERT INTO jobs (id, key, company, title, location, url, apply_url, description, lexical, first_seen, updated)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job.id, key, job.company, job.title, job.location, job.url, job.apply_url, job.description, job.lexical, now, now),
            )
            new += 1
        self._db.commit()
        if new:
            logger.info("Stored %d new job(s) (of %d scanned)", new, len(jobs))
        return new

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        return Job(row["id"], row["company"], row["title"], row["location"], row["url"], row["apply_url"], row["description"], row["lexical"])

    @classmethod
    def _stored(cls, row: sqlite3.Row) -> Stored:
        return Stored(cls._job(row), row["status"], row["score"], row["note"])

    def sent(self) -> list[Sent]:
        """Every job tried, the newest first."""
        marks = ",".join("?" * len(SENT_WORDS))
        rows = self._db.execute(f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY COALESCE(sent_at, updated) DESC", tuple(SENT_WORDS)).fetchall()
        return [Sent(self._job(row), row["status"], row["note"] or "", row["sent_at"] or row["updated"], self._proof(row), row["cost"], row["reason"] or "") for row in rows]

    @staticmethod
    def _proof(row: sqlite3.Row) -> Proof:
        return Proof(row["sent_at"] or "", row["final_url"] or "", row["verdict"] or "", row["verdict_evidence"] or "", row["page_text"] or "", row["screenshot"] or "")

    def get(self, job_id: str) -> Stored | None:
        row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._stored(row) if row else None

    def with_status(self, status: str) -> list[Stored]:
        """The postings in this status, the best fit by title first."""
        rows = self._db.execute("SELECT * FROM jobs WHERE status = ? ORDER BY lexical DESC, rowid", (status,)).fetchall()
        return [self._stored(row) for row in rows]

    def forget_untried(self) -> None:
        """Every job the person has not applied to is dropped, so a new search lists its own jobs and no others. A job that
        was tried stays, with how it went."""
        marks = ",".join("?" * len(SENT_WORDS))
        self._db.execute(f"DELETE FROM jobs WHERE status NOT IN ({marks})", tuple(SENT_WORDS))
        self._db.commit()

    def all(self) -> list[Stored]:
        """What the person sees, the best first: the scored by the score and the title's fit together, then the rest by the title's fit."""
        items = [self._stored(row) for row in self._db.execute("SELECT * FROM jobs").fetchall()]
        scored = sorted(
            (item for item in items if item.score is not None),
            key=lambda item: (-(item.score + LEXICAL_SHARE * item.job.lexical), -item.job.lexical, item.job.id),
        )
        rest = sorted((item for item in items if item.score is None), key=lambda item: (-item.job.lexical, item.job.id))
        return scored + rest

    # The accounts the applications made, one per site: next time the model signs in instead of registering again.
    def account(self, host: str) -> tuple[str, str] | None:
        """The email an account was made with on this host, and when; None where there is none."""
        row = self._db.execute("SELECT email, made_at FROM accounts WHERE host = ?", (host.lower(),)).fetchone()
        return (row["email"], row["made_at"]) if row else None

    def set_account(self, host: str, email: str) -> None:
        self._db.execute(
            "INSERT INTO accounts (host, email, made_at) VALUES (?, ?, ?) ON CONFLICT(host) DO UPDATE SET email = excluded.email",
            (host.lower(), email, _now()),
        )
        self._db.commit()

    # The answers: what the person said about themselves, given to the model with the CV when a form is filled.
    def answers(self) -> dict[str, str]:
        """The answers in plain words. A secret one kept plain by an older AIHawk is sealed now, on this first read."""
        rows = self._db.execute("SELECT name, value FROM answers ORDER BY rowid").fetchall()
        for row in rows:
            if row["name"] in SECRET_ANSWERS and not is_sealed(row["value"]):
                self._db.execute("UPDATE answers SET value = ? WHERE name = ?", (seal(row["value"], self._key_file), row["name"]))
                self._db.commit()
        return {row["name"]: unseal(row["value"], self._key_file) for row in rows}

    def _at_rest(self, name: str, value: str) -> str:
        """How an answer is written to the store: sealed when it is a secret, as it is otherwise."""
        return seal(value, self._key_file) if name in SECRET_ANSWERS else value

    def answers_text(self) -> str:
        """The answers as the model reads them: one line each, name and value."""
        return "\n".join(f"{name}: {value}" for name, value in self.answers().items())

    def add_answers(self, answers: dict[str, str], source: str) -> None:
        """Answers that are new. One already there is kept: what the person said wins over what is read again from a CV."""
        rows = [(name, self._at_rest(name, value.strip()), source, _now()) for name, value in answers.items() if value and value.strip()]
        self._db.executemany("INSERT OR IGNORE INTO answers (name, value, source, updated) VALUES (?, ?, ?, ?)", rows)
        self._db.commit()

    def set_answer(self, name: str, value: str, source: str = "person") -> None:
        """One answer as the person changes it; an empty value removes it."""
        if value.strip():
            self._db.execute(
                "INSERT INTO answers (name, value, source, updated) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value, source = excluded.source, updated = excluded.updated",
                (name, self._at_rest(name, value.strip()), source, _now()),
            )
        else:
            self._db.execute("DELETE FROM answers WHERE name = ?", (name,))
        self._db.commit()

    def set_score(self, job_id: str, score: float) -> None:
        self._db.execute("UPDATE jobs SET status = 'scored', score = ?, updated = ? WHERE id = ?", (score, _now(), job_id))
        self._db.commit()

    def set_statuses(self, job_ids: list[str], status: str) -> None:
        self._db.executemany("UPDATE jobs SET status = ?, updated = ? WHERE id = ?", [(status, _now(), job_id) for job_id in job_ids])
        self._db.commit()

    def set_description(self, job_id: str, description: str) -> None:
        self._db.execute("UPDATE jobs SET description = ?, updated = ? WHERE id = ?", (description, _now(), job_id))
        self._db.commit()

    def set_status(self, job_id: str, status: str, note: str = "", reason: str = "") -> None:
        self._db.execute("UPDATE jobs SET status = ?, note = ?, reason = ?, updated = ? WHERE id = ?", (status, note, reason, _now(), job_id))
        self._db.commit()

    def set_cost(self, job_id: str, cost: float) -> None:
        self._db.execute("UPDATE jobs SET cost = ? WHERE id = ?", (cost, job_id))
        self._db.commit()

    def set_proof(self, job_id: str, proof: Proof) -> None:
        self._db.execute(
            "UPDATE jobs SET sent_at = ?, final_url = ?, verdict = ?, verdict_evidence = ?, page_text = ?, screenshot = ? WHERE id = ?",
            (proof.at or None, proof.url, proof.verdict, proof.evidence, proof.text, proof.screenshot, job_id),
        )
        self._db.commit()

    def save_match_report(self, job_id: str, report: Any) -> None:
        payload = report.model_dump(mode="json") if hasattr(report, "model_dump") else dict(report)
        score_100 = int(payload.get("match_score", 0))
        self._db.execute(
            "UPDATE jobs SET match_score_100 = ?, match_report_json = ?, updated = ? WHERE id = ?",
            (score_100, json.dumps(payload, ensure_ascii=False), _now(), job_id),
        )
        self._db.commit()

    def get_match_report(self, job_id: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT match_report_json FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if not row or not row["match_report_json"]:
            return None
        return dict(json.loads(row["match_report_json"]))

    # PFE catalogue persistence & deduplication.

    def has_pfe_document(self, sha256: str) -> bool:
        return self._db.execute("SELECT 1 FROM pfe_documents WHERE sha256 = ?", (sha256,)).fetchone() is not None

    def save_pfe_catalogue(self, doc: Any, reports: list[Any]) -> None:
        now = _now()
        self._db.execute(
            "INSERT OR REPLACE INTO pfe_documents (sha256, filename, file_type, page_count, processed_at) VALUES (?, ?, ?, ?, ?)",
            (doc.sha256, doc.filename, doc.file_type, len(doc.pages), now),
        )
        for report in reports:
            subj = report.subject
            report_json = report.model_dump_json() if hasattr(report, "model_dump_json") else json.dumps(report, ensure_ascii=False)
            self._db.execute(
                """INSERT OR REPLACE INTO pfe_subjects (
                    subject_id, document_sha256, document_name, page_number, company, title, description,
                    required_technologies_json, application_instructions, contact_email, contact_info,
                    deadline, location, compatibility_score, recommendation, report_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    subj.subject_id,
                    doc.sha256,
                    subj.document_name,
                    subj.page_number,
                    subj.company,
                    subj.title,
                    subj.description,
                    json.dumps(subj.required_technologies, ensure_ascii=False),
                    subj.application_instructions,
                    subj.contact_email,
                    subj.contact_info,
                    subj.deadline,
                    subj.location,
                    int(report.compatibility_score),
                    str(report.recommendation),
                    report_json,
                    "Discovered",
                    now,
                ),
            )
        self._db.commit()

    def pfe_reports_for_document(self, sha256: str) -> list[Any]:
        from jobscrapper.pfe_analysis import PFEAnalysisReport

        rows = self._db.execute(
            "SELECT report_json FROM pfe_subjects WHERE document_sha256 = ? ORDER BY compatibility_score DESC, page_number ASC",
            (sha256,),
        ).fetchall()
        return [PFEAnalysisReport.model_validate_json(row["report_json"]) for row in rows]

    def all_pfe_subjects(self) -> list[Any]:
        from jobscrapper.pfe_analysis import PFEAnalysisReport

        rows = self._db.execute(
            "SELECT report_json FROM pfe_subjects ORDER BY compatibility_score DESC, created_at DESC"
        ).fetchall()
        return [PFEAnalysisReport.model_validate_json(row["report_json"]) for row in rows]

    # Centralized application tracking.

    def upsert_application(self, record: ApplicationRecord) -> None:
        if record.status not in TRACKING_STATUSES:
            raise ValueError(f"Unsupported application status {record.status!r}; expected one of {TRACKING_STATUSES}")
        now = record.updated_at or _now()
        self._db.execute(
            """INSERT INTO applications (
                application_id, opportunity_id, opportunity_type, company, position, source,
                application_date, application_method, email_recipient, documents_submitted,
                status, response_received, follow_up_date, gmail_thread_id, gmail_draft_id,
                is_auto, notes, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(application_id) DO UPDATE SET
                status = excluded.status,
                application_date = CASE WHEN excluded.application_date != '' THEN excluded.application_date ELSE applications.application_date END,
                email_recipient = CASE WHEN excluded.email_recipient != '' THEN excluded.email_recipient ELSE applications.email_recipient END,
                documents_submitted = CASE WHEN excluded.documents_submitted != '' THEN excluded.documents_submitted ELSE applications.documents_submitted END,
                response_received = CASE WHEN excluded.response_received != '' THEN excluded.response_received ELSE applications.response_received END,
                follow_up_date = CASE WHEN excluded.follow_up_date != '' THEN excluded.follow_up_date ELSE applications.follow_up_date END,
                gmail_thread_id = CASE WHEN excluded.gmail_thread_id != '' THEN excluded.gmail_thread_id ELSE applications.gmail_thread_id END,
                gmail_draft_id = CASE WHEN excluded.gmail_draft_id != '' THEN excluded.gmail_draft_id ELSE applications.gmail_draft_id END,
                notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE applications.notes END,
                updated_at = excluded.updated_at""",
            (
                record.application_id,
                record.opportunity_id,
                record.opportunity_type,
                record.company,
                record.position,
                record.source,
                record.application_date,
                record.application_method,
                record.email_recipient,
                record.documents_submitted,
                record.status,
                record.response_received,
                record.follow_up_date,
                record.gmail_thread_id,
                record.gmail_draft_id,
                1 if record.is_auto else 0,
                record.notes,
                now,
            ),
        )
        self._db.commit()
        logger.info(
            "Upserted application id=%s company=%s position=%s method=%s status=%s",
            record.application_id,
            record.company,
            record.position,
            record.application_method,
            record.status,
        )

    def update_application_status(
        self,
        application_id: str,
        status: str,
        *,
        response_received: str | None = None,
        follow_up_date: str | None = None,
        gmail_thread_id: str | None = None,
        notes: str | None = None,
    ) -> None:
        if status not in TRACKING_STATUSES:
            raise ValueError(f"Unsupported application status {status!r}; expected one of {TRACKING_STATUSES}")
        fields = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, _now()]
        for col, val in (
            ("response_received", response_received),
            ("follow_up_date", follow_up_date),
            ("gmail_thread_id", gmail_thread_id),
            ("notes", notes),
        ):
            if val is not None:
                fields.append(f"{col} = ?")
                params.append(val)
        params.append(application_id)
        self._db.execute(f"UPDATE applications SET {', '.join(fields)} WHERE application_id = ?", params)
        self._db.commit()
        logger.info("Updated application id=%s status=%s", application_id, status)

    @staticmethod
    def _app_row(row: sqlite3.Row) -> ApplicationRecord:
        return ApplicationRecord(
            application_id=row["application_id"],
            opportunity_id=row["opportunity_id"],
            opportunity_type=row["opportunity_type"],
            company=row["company"],
            position=row["position"],
            source=row["source"],
            application_date=row["application_date"],
            application_method=row["application_method"],
            email_recipient=row["email_recipient"],
            documents_submitted=row["documents_submitted"],
            status=row["status"],
            response_received=row["response_received"],
            follow_up_date=row["follow_up_date"],
            gmail_thread_id=row["gmail_thread_id"],
            gmail_draft_id=row["gmail_draft_id"],
            is_auto=bool(row["is_auto"]),
            notes=row["notes"],
            updated_at=row["updated_at"],
        )

    def list_applications(self, status: str | None = None) -> list[ApplicationRecord]:
        if status is not None:
            rows = self._db.execute(
                "SELECT * FROM applications WHERE status = ? ORDER BY updated_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = self._db.execute("SELECT * FROM applications ORDER BY updated_at DESC").fetchall()
        return [self._app_row(row) for row in rows]

    def has_submitted_application(self, opportunity_id: str, company: str = "", position: str = "") -> bool:
        sent_statuses = ("Sent", "Under review", "Interview", "Accepted", "Rejected")
        marks = ",".join("?" * len(sent_statuses))
        row = self._db.execute(
            f"SELECT 1 FROM applications WHERE opportunity_id = ? AND status IN ({marks})",
            (opportunity_id, *sent_statuses),
        ).fetchone()
        if row is not None:
            return True
        if company.strip() and position.strip():
            row2 = self._db.execute(
                f"SELECT 1 FROM applications WHERE lower(company) = lower(?) AND lower(position) = lower(?) AND status IN ({marks})",
                (company.strip(), position.strip(), *sent_statuses),
            ).fetchone()
            if row2 is not None:
                return True
        return False

    def daily_auto_applications_count(self, date_prefix: str | None = None) -> int:
        day = date_prefix or datetime.now(UTC).date().isoformat()
        row = self._db.execute(
            "SELECT count(*) FROM applications WHERE is_auto = 1 AND application_date LIKE ?",
            (f"{day}%",),
        ).fetchone()
        return int(row[0]) if row else 0
