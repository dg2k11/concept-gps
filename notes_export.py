"""Downloadable study notes for a ConceptGPS route, as a Word document or a PDF.

Both formats share one outline (title, what the reading is about, the route, each step with its
summary, example, and source quote, and the ideas left out), so they always say the same thing.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml.shared import OxmlElement, qn
from docx.shared import Pt, RGBColor
from fpdf import FPDF

from ingest import timestamp_to_seconds
from models import ConceptGraphExtraction

FONT_DIR = Path(__file__).parent / "assets" / "fonts"

INK = (17, 24, 39)
MUTED = (100, 116, 139)
ACCENT = (29, 78, 216)
RULE = (226, 232, 240)


@dataclass
class NoteStep:
    number: int
    title: str
    minutes: int
    summary: str
    example: str
    quote: str
    where: str
    link: str = ""
    done: bool = False
    builds_on: list[str] = field(default_factory=list)


@dataclass
class StudyNotes:
    title: str
    thesis: str
    goal: str
    total_minutes: int
    source_label: str
    steps: list[NoteStep]
    known: list[str] = field(default_factory=list)
    later: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    """Drops control characters that Word and PDF files can't hold."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", str(text or "")).strip()


def gather_notes(
    extraction: ConceptGraphExtraction,
    ordered_ids: list[str],
    goal_label: str,
    total_minutes: int,
    *,
    done_ids: set[str] | None = None,
    source_label: str = "Reading",
    source_type: str = "",
    source_url: str = "",
    known_ids: list[str] | None = None,
    later_ids: list[str] | None = None,
) -> StudyNotes:
    """Collects everything the notes show, in route order."""
    done = done_ids or set()
    node_by_id = {n.id: n for n in extraction.nodes}
    parents: dict[str, list[str]] = {n.id: [] for n in extraction.nodes}
    for e in extraction.edges:
        if e.target in parents and e.source in node_by_id:
            parents[e.target].append(node_by_id[e.source].title)
    is_video = source_type == "youtube"
    steps = []
    for number, nid in enumerate(ordered_ids, start=1):
        node = node_by_id[nid]
        link = ""
        if is_video:
            where = f"Said around {node.source_location}"
            secs = timestamp_to_seconds(node.source_location)
            if secs is not None and source_url:
                link = f"{source_url}{'&' if '?' in source_url else '?'}t={secs}s"
        else:
            where = f"From {node.source_location}"
        steps.append(
            NoteStep(
                number=number,
                title=_clean(node.title),
                minutes=node.read_minutes,
                summary=_clean(node.summary),
                example=_clean(node.example),
                quote=_clean(node.source_quote),
                where=_clean(where),
                link=link,
                done=nid in done,
                builds_on=[_clean(t) for t in parents.get(nid, [])],
            )
        )
    return StudyNotes(
        title=_clean(extraction.doc_title),
        thesis=_clean(extraction.doc_thesis),
        goal=goal_label,
        total_minutes=total_minutes,
        source_label=source_label,
        steps=steps,
        known=[_clean(node_by_id[i].title) for i in (known_ids or []) if i in node_by_id],
        later=[_clean(node_by_id[i].title) for i in (later_ids or []) if i in node_by_id],
    )


def notes_filename(notes: StudyNotes, extension: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", notes.title.lower()).strip("-")[:60] or "conceptgps"
    return f"{slug}-study-notes.{extension}"


def _route_line(notes: StudyNotes) -> str:
    word = "step" if len(notes.steps) == 1 else "steps"
    return f"Your route: {notes.goal}, {len(notes.steps)} {word}, about {notes.total_minutes} min."


def _byline(notes: StudyNotes) -> str:
    return f"Study notes from ConceptGPS  ·  {notes.source_label}  ·  {date.today():%B %-d, %Y}"


# ---------------------------------------------------------------------------
# Word
# ---------------------------------------------------------------------------
def _add_hyperlink(paragraph, url: str, text: str) -> None:
    r_id = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1D4ED8")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(color)
    props.append(underline)
    run.append(props)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def build_notes_docx(notes: StudyNotes) -> bytes:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.2

    def muted(paragraph, text: str, size: float = 10, italic: bool = False):
        run = paragraph.add_run(text)
        run.font.size = Pt(size)
        run.font.color.rgb = RGBColor(*MUTED)
        run.italic = italic
        return run

    title = doc.add_heading(notes.title, level=0)
    title.runs[0].font.color.rgb = RGBColor(*INK)
    muted(doc.add_paragraph(), _byline(notes))
    if notes.thesis:
        doc.add_paragraph().add_run(notes.thesis).italic = True
    doc.add_paragraph().add_run(_route_line(notes)).bold = True

    for step in notes.steps:
        heading = doc.add_heading(f"{step.number}. {step.title}", level=2)
        for run in heading.runs:
            run.font.color.rgb = RGBColor(*INK)
        meta = doc.add_paragraph()
        muted(meta, f"{step.minutes} min" + ("  ·  Done" if step.done else ""))
        if step.builds_on:
            muted(meta, "  ·  Builds on: " + ", ".join(step.builds_on))
        doc.add_paragraph(step.summary)
        if step.example:
            p = doc.add_paragraph()
            p.add_run("In practice: ").bold = True
            p.add_run(step.example)
        if step.quote:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(14)
            muted(p, f"\u201c{step.quote}\u201d  ", size=10.5, italic=True)
            muted(p, step.where + ("  " if step.link else ""), size=10)
            if step.link:
                _add_hyperlink(p, step.link, "Watch this moment")

    if notes.known or notes.later:
        doc.add_heading("Not in this route", level=2)
        if notes.known:
            p = doc.add_paragraph()
            p.add_run("Skipped because you know them: ").bold = True
            p.add_run(", ".join(notes.known))
        if notes.later:
            p = doc.add_paragraph()
            p.add_run("Left for later: ").bold = True
            p.add_run(", ".join(notes.later))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
class _NotesPDF(FPDF):
    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("DejaVu", "", 8.5)
        self.set_text_color(*MUTED)
        self.cell(0, 6, f"ConceptGPS study notes  ·  page {self.page_no()}", align="C")


def build_notes_pdf(notes: StudyNotes) -> bytes:
    pdf = _NotesPDF(format="Letter", unit="mm")
    pdf.set_margins(20, 18, 20)
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.add_font("DejaVu", "I", str(FONT_DIR / "DejaVuSans-Oblique.ttf"))
    pdf.set_title(notes.title)
    pdf.set_author("ConceptGPS")
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin

    def para(text: str, size: float, style: str = "", color=INK, height: float = 5.6, after: float = 2.0):
        pdf.set_font("DejaVu", style, size)
        pdf.set_text_color(*color)
        pdf.multi_cell(width, height, text, align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(after)

    para(notes.title, 19, "B", height=8.5, after=1.5)
    para(_byline(notes), 9.5, color=MUTED, after=4)
    if notes.thesis:
        para(notes.thesis, 11.5, "I", height=6, after=3)
    para(_route_line(notes), 11.5, "B", height=6, after=4)

    for step in notes.steps:
        if pdf.get_y() > pdf.h - 60:
            pdf.add_page()
        pdf.set_draw_color(*RULE)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(3.5)
        para(f"{step.number}.  {step.title}", 14, "B", height=7, after=0.8)
        meta = f"{step.minutes} min" + ("  ·  Done \u2713" if step.done else "")
        if step.builds_on:
            meta += "  ·  Builds on: " + ", ".join(step.builds_on)
        para(meta, 9.5, color=MUTED, height=5, after=2.2)
        para(step.summary, 11.5, height=6, after=2.2)
        if step.example:
            pdf.set_font("DejaVu", "B", 11)
            pdf.set_text_color(*INK)
            pdf.write(6, "In practice: ")
            pdf.set_font("DejaVu", "", 11)
            pdf.write(6, step.example)
            pdf.ln(8)
        if step.quote:
            pdf.set_x(pdf.l_margin + 4)
            pdf.set_font("DejaVu", "I", 10)
            pdf.set_text_color(*MUTED)
            pdf.multi_cell(width - 4, 5.4, f"\u201c{step.quote}\u201d", align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.set_x(pdf.l_margin + 4)
            pdf.set_font("DejaVu", "", 9.5)
            pdf.write(5.4, step.where)
            if step.link:
                pdf.write(5.4, "  ·  ")
                pdf.set_text_color(*ACCENT)
                pdf.write(5.4, "Watch this moment", link=step.link)
            pdf.ln(9)
        else:
            pdf.ln(2)

    if notes.known or notes.later:
        if pdf.get_y() > pdf.h - 45:
            pdf.add_page()
        pdf.set_draw_color(*RULE)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(3.5)
        para("Not in this route", 13, "B", height=7, after=1.5)
        for label, items in (("Skipped because you know them: ", notes.known), ("Left for later: ", notes.later)):
            if items:
                pdf.set_font("DejaVu", "B", 10.5)
                pdf.set_text_color(*INK)
                pdf.write(5.8, label)
                pdf.set_font("DejaVu", "", 10.5)
                pdf.write(5.8, ", ".join(items))
                pdf.ln(8)

    return bytes(pdf.output())
