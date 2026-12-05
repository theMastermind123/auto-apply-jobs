"""PDF and DOCX document extraction with page-level tracking, SHA-256 deduplication, and OCR fallback."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from jobscrapper.llm_provider import LLMProvider

logger = logging.getLogger("jobscrapper.documents")

_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MIN_PAGE_TEXT_CHARS = 30

OCRFunction = Callable[[bytes, str, int], Awaitable[str]]


class DocumentError(Exception):
    """Raised when an uploaded PDF or DOCX cannot be opened or parsed."""


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str
    used_ocr: bool = False


@dataclass(frozen=True)
class ExtractedDocument:
    path: Path
    filename: str
    sha256: str
    file_type: str
    pages: list[PageText] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(f"[Page {p.page_number}]\n{p.text}" for p in self.pages if p.text.strip())


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _render_pdf_page_png(pdf_path: Path, page_number: int) -> bytes | None:
    """Render a single 1-indexed PDF page to PNG bytes using `pdftoppm` if installed."""
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "page"
        try:
            subprocess.run(
                [pdftoppm, "-png", "-r", "200", "-f", str(page_number), "-l", str(page_number), str(pdf_path), str(prefix)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("pdftoppm failed for %s page %d: %s", pdf_path.name, page_number, exc)
            return None
        rendered = sorted(Path(tmp).glob("page-*.png"))
        return rendered[0].read_bytes() if rendered else None


def _tesseract_ocr_png(png_bytes: bytes) -> str:
    """Run local Tesseract OCR on PNG bytes when `tesseract` CLI is installed."""
    tesseract = shutil.which("tesseract")
    if not tesseract:
        return ""
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        tmp.write(png_bytes)
        tmp.flush()
        try:
            proc = subprocess.run(
                [tesseract, tmp.name, "stdout", "-l", "eng+fra"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                proc = subprocess.run(
                    [tesseract, tmp.name, "stdout"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""


async def _gemini_ocr_bytes(provider: LLMProvider, model: str, data: bytes, mime_type: str, page_number: int) -> str:
    """Use Gemini multimodal capabilities to transcribe scanned PDF pages accurately."""
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    parsed, _ = await provider.generate_structured(
        model=model,
        system="Transcribe all readable text from this document page verbatim. Preserve headings, tables, emails, and URLs.",
        prompt=f"Transcribe page {page_number} cleanly.",
        schema_name="ocr_page",
        schema=schema,
        parts=[{"type": "bytes", "mime_type": mime_type, "data": data}],
        temperature=0.0,
    )
    return str(parsed.get("text") or "").strip()


def _extract_docx_pages(path: Path) -> list[PageText]:
    """Extract DOCX paragraphs and tables, splitting on explicit Word page breaks."""
    try:
        with zipfile.ZipFile(path) as archive:
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except (OSError, zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise DocumentError(f"{path.name} could not be opened as DOCX: {exc}") from exc

    pages: list[list[str]] = [[]]
    body = root.find(f"{_WORD_NS}body")
    container = body if body is not None else root

    for element in container:
        tag = element.tag
        if tag == f"{_WORD_NS}p":
            has_break = any(
                br.get(f"{_WORD_NS}type") == "page"
                for br in element.iter(f"{_WORD_NS}br")
            )
            line = "".join(node.text or "" for node in element.iter(f"{_WORD_NS}t")).strip()
            if line:
                pages[-1].append(line)
            if has_break and pages[-1]:
                pages.append([])
        elif tag == f"{_WORD_NS}tbl":
            for row in element.iter(f"{_WORD_NS}tr"):
                cells = [
                    " ".join("".join(t.text or "" for t in p.iter(f"{_WORD_NS}t")).split())
                    for p in row.iter(f"{_WORD_NS}tc")
                ]
                row_text = " | ".join(c for c in cells if c)
                if row_text:
                    pages[-1].append(row_text)

    out = [
        PageText(page_number=idx, text="\n".join(lines).strip(), used_ocr=False)
        for idx, lines in enumerate(pages, 1)
        if "\n".join(lines).strip()
    ]
    return out or [PageText(page_number=1, text="", used_ocr=False)]


async def extract_document(
    path: Path,
    *,
    provider: LLMProvider | None = None,
    ocr_model: str = "gemini-3.8-flash",
    ocr_fn: OCRFunction | None = None,
) -> ExtractedDocument:
    """Extract text per page from a PDF or DOCX, falling back to OCR on scanned PDF pages."""
    if not path.is_file():
        raise DocumentError(f"Document not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in (".pdf", ".docx", ".txt", ".md"):
        raise DocumentError(f"Unsupported document format {suffix!r}; expected .pdf or .docx.")

    sha256 = compute_sha256(path)
    if suffix == ".docx":
        return ExtractedDocument(path=path, filename=path.name, sha256=sha256, file_type="docx", pages=_extract_docx_pages(path))

    if suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
        return ExtractedDocument(path=path, filename=path.name, sha256=sha256, file_type=suffix.lstrip("."), pages=[PageText(1, text)])

    # PDF extraction with per-page OCR fallback
    try:
        reader = PdfReader(path)
        raw_pages = [re.sub(r"\n\s*\n+", "\n\n", (page.extract_text() or "")).strip() for page in reader.pages]
    except (OSError, PyPdfError) as exc:
        raise DocumentError(f"{path.name} could not be read as PDF: {exc}") from exc

    extracted_pages: list[PageText] = []
    pdf_bytes: bytes | None = None
    for page_num, text in enumerate(raw_pages, 1):
        if len(text) >= MIN_PAGE_TEXT_CHARS:
            extracted_pages.append(PageText(page_number=page_num, text=text, used_ocr=False))
            continue
        logger.info("Triggering OCR fallback for %s page %d (text_chars=%d)", path.name, page_num, len(text))

        ocr_text = ""
        png_bytes = _render_pdf_page_png(path, page_num)
        if ocr_fn is not None:
            payload = png_bytes if png_bytes is not None else path.read_bytes()
            mime = "image/png" if png_bytes is not None else "application/pdf"
            ocr_text = (await ocr_fn(payload, mime, page_num)).strip()
        else:
            if png_bytes is not None:
                ocr_text = _tesseract_ocr_png(png_bytes)
            if not ocr_text and provider is not None:
                if png_bytes is not None:
                    ocr_text = await _gemini_ocr_bytes(provider, ocr_model, png_bytes, "image/png", page_num)
                else:
                    if pdf_bytes is None:
                        pdf_bytes = path.read_bytes()
                    ocr_text = await _gemini_ocr_bytes(provider, ocr_model, pdf_bytes, "application/pdf", page_num)

        extracted_pages.append(PageText(page_number=page_num, text=ocr_text or text, used_ocr=bool(ocr_text)))

    return ExtractedDocument(path=path, filename=path.name, sha256=sha256, file_type="pdf", pages=extracted_pages)
