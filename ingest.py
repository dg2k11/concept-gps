"""Document ingestion for PDFs, web pages, YouTube videos, and pasted text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None

MAX_WORDS = 120000
MAX_PDF_PAGES = 400


def extract_youtube_video_id(url: str) -> str | None:
    """Extracts the 11-character YouTube video ID if `url` is a YouTube link, else None."""
    raw = url.strip()
    if not raw:
        return None
    if not re.match(r"^https?://", raw, re.IGNORECASE):
        raw = "https://" + raw
    parsed = urlparse(raw)
    host = (parsed.netloc or "").lower().removeprefix("www.").removeprefix("m.")
    vid = None
    if host == "youtu.be":
        parts = [p for p in parsed.path.split("/") if p]
        vid = parts[0] if parts else None
    elif host in ("youtube.com", "youtube-nocookie.com", "music.youtube.com"):
        parts = [p for p in parsed.path.split("/") if p]
        if parsed.path.rstrip("/") == "/watch":
            vid = parse_qs(parsed.query).get("v", [None])[0]
        elif len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            vid = parts[1]
    if vid and re.match(r"^[A-Za-z0-9_-]{11}$", vid):
        return vid
    return None


def canonical_youtube_url(url: str) -> str | None:
    vid = extract_youtube_video_id(url)
    return f"https://www.youtube.com/watch?v={vid}" if vid else None


def pick_source(pdf_name: str | None, link: str, text: str) -> tuple[str | None, str]:
    """Decides what to build a map from. A PDF wins over a link, and a link wins over pasted text.

    Returns (kind, value) where kind is "pdf", "youtube", "url", or "text", or (None, message)
    with a plain-language hint when nothing usable was provided.
    """
    if pdf_name:
        return "pdf", pdf_name
    link = (link or "").strip()
    if link:
        yt = canonical_youtube_url(link)
        if yt:
            return "youtube", yt
        if len(link.split()) > 1:
            if len(link.split()) >= 60:
                return "text", link
            return None, (
                "That doesn't look like a link. Paste a web address that starts with https://, "
                "or use Paste text instead."
            )
        if "." not in link:
            return None, "That doesn't look like a web address. Paste a link that starts with https://."
        return "url", link
    text = (text or "").strip()
    if text:
        if len(text.split()) == 1:
            yt = canonical_youtube_url(text)
            if yt:
                return "youtube", yt
            if re.match(r"^(https?://|www\.)", text, re.IGNORECASE):
                return "url", text
        return "text", text
    return None, "Add a PDF, paste a link, or paste some text first."


def timestamp_to_seconds(location: str) -> int | None:
    """Parses 'MM:SS' or 'HH:MM:SS' from a video location string into integer seconds."""
    m = re.search(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})", location or "")
    if not m:
        return None
    hrs = int(m.group(1) or 0)
    mins = int(m.group(2))
    secs = int(m.group(3))
    return hrs * 3600 + mins * 60 + secs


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
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("We couldn't open this PDF. It may be damaged or not really a PDF.") from exc
    if doc.needs_pass:
        doc.close()
        raise ValueError("This PDF is password-protected. Remove the password and upload it again.")
    pages = []
    page_limit = min(len(doc), MAX_PDF_PAGES)
    for idx in range(page_limit):
        page_text = clean_whitespace(doc[idx].get_text("text"))
        if page_text:
            pages.append(f"[Page {idx + 1}]\n{page_text}")
    doc.close()

    combined = "\n\n".join(pages)
    if not combined:
        raise ValueError(
            "This PDF has no selectable text (it may be a scanned image). "
            "Try a text-based PDF, or paste the text instead."
        )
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


def ingest_url(url: str, timeout: int = 15) -> IngestedDocument:
    raw = url.strip()
    if raw and not re.match(r"^https?://", raw, re.IGNORECASE):
        raw = "https://" + raw
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ConceptGPS-CS221/1.0; +https://stanford.edu)",
        "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
    }
    resp = requests.get(raw, headers=headers, timeout=timeout)
    resp.raise_for_status()

    # Links straight to a PDF (papers, reports) are read like an uploaded PDF
    content_type = resp.headers.get("Content-Type", "").lower()
    if "application/pdf" in content_type or resp.content[:5] == b"%PDF-":
        name = urlparse(resp.url or raw).path.rsplit("/", 1)[-1] or "linked-document"
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        return ingest_pdf_bytes(resp.content, name)

    return html_to_document(resp.text, url)


def html_to_document(page_html: str, url: str = "") -> IngestedDocument:
    """Pulls the readable article text out of a web page, including older pages without <p> tags."""
    soup = BeautifulSoup(page_html, "html.parser")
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
        # Older or hand-made pages (essays laid out with <br> and <font>) have no <p> tags.
        # Fall back to the visible text, keeping sentence-like lines and dropping menu crumbs.
        raw_lines = [clean_whitespace(t) for t in main.get_text("\n").split("\n")]
        fallback = clean_whitespace("\n".join(t for t in raw_lines if len(t.split()) >= 4))
        if len(fallback.split()) > len(combined.split()):
            combined = fallback
    if len(combined.split()) < 80:
        raise ValueError(
            "We couldn't find enough readable text on that page. It may need a login or load its text "
            "with scripts. Try pasting the text instead."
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
        raise ValueError(
            "Please paste at least a few paragraphs (about 60 words or more) so there are enough ideas to map."
        )
    text, word_count, was_cut = truncate_by_words(cleaned)
    return IngestedDocument(
        title=title.strip() or "Pasted Reading",
        source_type="text",
        full_text=text,
        word_count=word_count,
        truncated=was_cut,
    )
