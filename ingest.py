"""Document ingestion for PDFs, web pages, and pasted text."""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None

MAX_WORDS = 120000
MAX_PDF_PAGES = 400


@dataclass
class IngestedDocument:
    title: str
    source_type: str  # "pdf", "url", or "text"
    full_text: str
    word_count: int
    truncated: bool = False


def clean_whitespace(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_by_words(text: str, max_words: int = MAX_WORDS) -> tuple[str, int, bool]:
    words = text.split()
    if len(words) <= max_words:
        return text, len(words), False
    return " ".join(words[:max_words]), max_words, True


def ingest_pdf_bytes(pdf_bytes: bytes, filename: str = "uploaded.pdf") -> IngestedDocument:
    if fitz is None:
        raise RuntimeError("PyMuPDF is not installed. Run: pip install pymupdf")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    page_limit = min(len(doc), MAX_PDF_PAGES)
    for idx in range(page_limit):
        page_text = clean_whitespace(doc[idx].get_text("text"))
        if page_text:
            pages.append(f"[Page {idx + 1}]\n{page_text}")
    doc.close()

    combined = "\n\n".join(pages)
    if not combined:
        raise ValueError("No selectable text found in this PDF. Try a text-based PDF or paste text.")
    text, word_count, was_cut = truncate_by_words(combined)
    was_cut = was_cut or (len(pages) >= MAX_PDF_PAGES)
    title = re.sub(r"\.pdf$", "", filename, flags=re.IGNORECASE).replace("_", " ").strip()
    return IngestedDocument(
        title=title or "Uploaded PDF",
        source_type="pdf",
        full_text=text,
        word_count=word_count,
        truncated=was_cut,
    )


def ingest_url(url: str, timeout: int = 12) -> IngestedDocument:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ConceptGPS-CS221/1.0; +https://stanford.edu)"
    }
    resp = requests.get(url.strip(), headers=headers, timeout=timeout)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else url

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "form"]):
        tag.decompose()

    main = soup.find("article") or soup.find("main") or soup.body or soup
    blocks = []
    for elem in main.find_all(["h1", "h2", "h3", "p", "li"]):
        line = clean_whitespace(elem.get_text(" ", strip=True))
        if len(line) < 25 and elem.name not in ("h1", "h2", "h3"):
            continue
        if elem.name in ("h1", "h2", "h3"):
            blocks.append(f"\n[Section: {line}]")
        else:
            blocks.append(line)

    combined = clean_whitespace("\n".join(blocks))
    if len(combined.split()) < 80:
        raise ValueError(
            "Could not extract enough readable text from that URL (the site may require login or JS). "
            "Try pasting the article text directly."
        )
    text, word_count, was_cut = truncate_by_words(combined)
    return IngestedDocument(
        title=title[:120],
        source_type="url",
        full_text=text,
        word_count=word_count,
        truncated=was_cut,
    )


def ingest_pasted_text(raw_text: str, title: str = "Pasted Reading") -> IngestedDocument:
    cleaned = clean_whitespace(raw_text)
    if len(cleaned.split()) < 60:
        raise ValueError("Please paste at least ~60 words so ConceptGPS can build a meaningful map.")
    text, word_count, was_cut = truncate_by_words(cleaned)
    return IngestedDocument(
        title=title.strip() or "Pasted Reading",
        source_type="text",
        full_text=text,
        word_count=word_count,
        truncated=was_cut,
    )
