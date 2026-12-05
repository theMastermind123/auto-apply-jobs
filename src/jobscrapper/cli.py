"""aihawk [your resume] or aihawk <subcommand>: TUI and personal job/PFE assistant CLI."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from jobscrapper import __version__
from jobscrapper.application_manager import ApplicationAssistant
from jobscrapper.config import DRY_RUN_ENV, ConfigError, default_home, load_config
from jobscrapper.database import DatabaseError
from jobscrapper.gmail_client import GmailClient
from jobscrapper.job_discovery import (
    ArbeitnowPublicSource,
    CompanyCareerPageSource,
    DiscoverySource,
    GreenhouseBoardSource,
    JobDiscoveryService,
    LeverBoardSource,
    LibraryDiscoverySource,
)
from jobscrapper.library import Library
from jobscrapper.llm import make_provider
from jobscrapper.logging_setup import setup_logging
from jobscrapper.pfe_analysis import process_pfe_catalogue
from jobscrapper.plugins import PluginError
from jobscrapper.profile import install_resume
from jobscrapper.resume_intelligence import load_profile
from jobscrapper.store import Store

console = Console()
logger = logging.getLogger("jobscrapper.cli")


class _DefaultGroup(click.Group):
    """Route `aihawk [resume]` or unrecognized flags to `tui` while supporting explicit subcommands."""

    def __init__(self, *args: Any, default_cmd: str = "tui", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.default_cmd = default_cmd

    def resolve_command(self, ctx: click.Context, args: list[str]) -> tuple[str | None, click.Command | None, list[str]]:
        if args and args[0] in self.commands:
            return super().resolve_command(ctx, args)
        if args and args[0] in ("--help", "-h", "--version"):
            return super().resolve_command(ctx, args)
        return self.default_cmd, self.commands[self.default_cmd], args


@click.group(cls=_DefaultGroup, invoke_without_command=True)
@click.version_option(__version__)
@click.pass_context
def main(ctx: click.Context) -> None:
    """AIHawk — Gemini-powered personal job & PFE recruitment assistant."""
    setup_logging()
    logger.info("CLI invoked subcommand=%s args=%s", ctx.invoked_subcommand, sys.argv[1:])
    if ctx.invoked_subcommand is None:
        ctx.invoke(tui, resume=None)


@main.command()
@click.argument("resume", required=False, type=click.Path(exists=True, dir_okay=False, path_type=Path))
def tui(resume: Path | None) -> None:
    """Launch the interactive AIHawk terminal UI."""
    from jobscrapper.tui import AIHawk

    AIHawk(default_home().resolve(), resume.resolve() if resume else None).run()


@main.command()
@click.argument("resume", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--workspace", type=click.Path(path_type=Path), default=default_home, show_default=True)
def profile(resume: Path, workspace: Path) -> None:
    """Analyze a resume into a structured professional profile (`profile.json`)."""
    cfg = load_config(workspace.resolve())
    provider = make_provider(cfg)
    store = Store(cfg.store_file)
    try:
        asyncio.run(install_resume(provider, cfg, resume.resolve(), store))
        cand = load_profile(cfg.profile_file)
    finally:
        store.close()
    console.print(f"[green]Profile saved to[/green] {cfg.profile_file}")
    if cand is not None:
        console.print(cand.summary_for_matching())


@main.command()
@click.option("--workspace", type=click.Path(path_type=Path), default=default_home, show_default=True)
@click.option("--greenhouse", multiple=True, help="Public Greenhouse board tokens.")
@click.option("--lever", multiple=True, help="Public Lever company slugs.")
@click.option("--career-url", multiple=True, help="Public company career page URLs (JSON-LD).")
@click.option("--arbeitnow/--no-arbeitnow", default=True, help="Include Arbeitnow public listings.")
@click.option("--location", "locations", multiple=True, help="Filter by location.")
@click.option("--category", "categories", multiple=True, help="Filter by category (ai_ml, cybersecurity, software_engineering, pfe_internship).")
@click.option("--limit", default=25, show_default=True)
def discover(
    workspace: Path,
    greenhouse: tuple[str, ...],
    lever: tuple[str, ...],
    career_url: tuple[str, ...],
    arbeitnow: bool,
    locations: tuple[str, ...],
    categories: tuple[str, ...],
    limit: int,
) -> None:
    """Discover and prioritize opportunities (Tunisia, France, Remote)."""
    cfg = load_config(workspace.resolve())
    sources: list[DiscoverySource] = [
        LibraryDiscoverySource(Library(cfg.data_dir / "library"), cfg.filters, cfg.max_age_days),
        *(GreenhouseBoardSource(tok) for tok in greenhouse),
        *(LeverBoardSource(slug) for slug in lever),
    ]
    if arbeitnow:
        sources.append(ArbeitnowPublicSource(max_pages=1))
    if career_url:
        sources.append(CompanyCareerPageSource(list(career_url)))

    service = JobDiscoveryService(sources)
    opps = asyncio.run(
        service.discover(
            locations=locations,
            categories=categories,
            priority_locations=cfg.filters.priority_locations,
        )
    )[:limit]

    store = Store(cfg.store_file)
    try:
        store.add_all([opp.to_job() for opp in opps])
    finally:
        store.close()

    table = Table(title=f"Discovered Opportunities ({len(opps)})")
    table.add_column("Company")
    table.add_column("Title")
    table.add_column("Location")
    table.add_column("Category")
    table.add_column("Source")
    for opp in opps:
        table.add_row(opp.company, opp.title, opp.location or ("Remote" if opp.is_remote else ""), opp.category, opp.source)
    console.print(table)


@main.command()
@click.argument("document", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--workspace", type=click.Path(path_type=Path), default=default_home, show_default=True)
@click.option("--company", default="", help="Default company name if omitted in document.")
@click.option("--force", is_flag=True, help="Re-process even if document hash was already processed.")
def pfe(document: Path, workspace: Path, company: str, force: bool) -> None:
    """Ingest a PFE PDF/DOCX catalogue, extract subjects, and rank against your CV."""
    cfg = load_config(workspace.resolve())
    provider = make_provider(cfg)
    cand = load_profile(cfg.profile_file)
    store = Store(cfg.store_file)
    try:
        _, reports = asyncio.run(
            process_pfe_catalogue(
                document.resolve(),
                provider=provider,
                model=cfg.llm_settings().model,
                profile=cand,
                store=store,
                force=force,
                default_company=company,
                priority_locations=cfg.filters.priority_locations,
            )
        )
    finally:
        store.close()

    table = Table(title=f"PFE Subjects ({len(reports)}) — {document.name}")
    table.add_column("Score", justify="right")
    table.add_column("Rec")
    table.add_column("Company")
    table.add_column("Subject")
    table.add_column("Page", justify="right")
    table.add_column("Contact")
    for rep in reports:
        s = rep.subject
        table.add_row(str(rep.compatibility_score), rep.recommendation, s.company, s.title, str(s.page_number), s.contact_email or s.contact_info)
    console.print(table)


@main.command("gmail-auth")
@click.option("--workspace", type=click.Path(path_type=Path), default=default_home, show_default=True)
def gmail_auth(workspace: Path) -> None:
    """Connect your Gmail account via OAuth2 (tokens stored encrypted at rest)."""
    cfg = load_config(workspace.resolve())
    gmail = GmailClient(cfg.gmail_settings(), cfg.store_file.with_name("secret.key"))
    gmail.authenticate()
    console.print("[green]Gmail OAuth2 connected and token encrypted locally.[/green]")


@main.command("gmail-sync")
@click.option("--workspace", type=click.Path(path_type=Path), default=default_home, show_default=True)
def gmail_sync(workspace: Path) -> None:
    """Monitor Gmail for replies and update tracked application statuses."""
    cfg = load_config(workspace.resolve())
    provider = make_provider(cfg) if not cfg.needs_api_key() else None
    gmail = GmailClient(cfg.gmail_settings(), cfg.store_file.with_name("secret.key"))
    store = Store(cfg.store_file)
    try:
        updates = asyncio.run(gmail.sync_application_responses(store, provider=provider, model=cfg.llm_settings().quick_model))
    finally:
        store.close()
    console.print(f"Updated {len(updates)} application(s) from Gmail responses.")


@main.command("prepare-pfe")
@click.argument("subject_id")
@click.option("--workspace", type=click.Path(path_type=Path), default=default_home, show_default=True)
@click.option("--to", "recipient", default="", help="Override recipient email address.")
@click.option("--cover-letter/--no-cover-letter", default=True)
@click.option("--draft", is_flag=True, help="Create a Gmail draft for review.")
@click.option("--approve", is_flag=True, help="Explicitly approve sending immediately (blocked if AIHAWK_DRY_RUN is set).")
@click.option("--dry-run", "is_dry_run", is_flag=True, help="Force AIHAWK_DRY_RUN=1 for this run.")
def prepare_pfe(subject_id: str, workspace: Path, recipient: str, cover_letter: bool, draft: bool, approve: bool, is_dry_run: bool) -> None:
    """Prepare a personalized PFE application package and optionally send after approval."""
    if is_dry_run:
        os.environ[DRY_RUN_ENV] = "1"
    cfg = load_config(workspace.resolve())
    cand = load_profile(cfg.profile_file)
    if cand is None:
        raise ConfigError("No structured CV profile found. Run `aihawk profile <resume>` first.")
    provider = make_provider(cfg)
    store = Store(cfg.store_file)
    try:
        reports = store.all_pfe_subjects()
        target = next((r for r in reports if r.subject.subject_id == subject_id), None)
        if target is None:
            raise ConfigError(f"PFE subject {subject_id!r} not found.")
        gmail = GmailClient(cfg.gmail_settings(), cfg.store_file.with_name("secret.key"))
        assistant = ApplicationAssistant(config=cfg, store=store, provider=provider, gmail=gmail)
        prepared = asyncio.run(
            assistant.prepare_pfe_application(
                profile=cand,
                subject=target.subject,
                report=target,
                recipient_email=recipient,
                include_cover_letter=cover_letter,
                create_gmail_draft=draft,
            )
        )
        console.print(json.dumps({"subject": prepared.email_subject, "to": prepared.recipient, "documents": prepared.documents, "draft_id": prepared.gmail_draft_id}, indent=2))
        if approve:
            rec = asyncio.run(assistant.submit_prepared(prepared, approved=True))
            console.print(f"[green]Status:[/green] {rec.status}")
    finally:
        store.close()


@main.command()
@click.option("--workspace", type=click.Path(path_type=Path), default=default_home, show_default=True)
@click.option("--status", default=None, help="Filter by status.")
def track(workspace: Path, status: str | None) -> None:
    """Show centralized application history across jobs and PFE subjects."""
    cfg = load_config(workspace.resolve())
    store = Store(cfg.store_file)
    try:
        apps = store.list_applications(status=status)
    finally:
        store.close()

    table = Table(title=f"Tracked Applications ({len(apps)})")
    table.add_column("Company")
    table.add_column("Position")
    table.add_column("Method")
    table.add_column("Status")
    table.add_column("Date")
    table.add_column("Follow-up")
    table.add_column("Response")
    for app in apps:
        table.add_row(app.company, app.position, app.application_method, app.status, app.application_date, app.follow_up_date, app.response_received[:50])
    console.print(table)


def run() -> None:
    # A Windows console's code page cannot print every company's name.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    setup_logging()
    try:
        main()
    except (ConfigError, DatabaseError, PluginError) as error:
        logger.error("CLI exited with error: %s", error)
        raise SystemExit(f"aihawk: {error}") from error
    except Exception as error:
        logger.exception("Unhandled CLI exception")
        raise SystemExit(f"aihawk: unexpected error ({type(error).__name__}); check logs/aihawk.log") from error
