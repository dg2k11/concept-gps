"""Visual assets for ConceptGPS: page styles, brand mark, landing illustration, and small HTML blocks."""

from __future__ import annotations

import html
from urllib.parse import quote

_UPLOAD_ICON_URI = "data:image/svg+xml," + quote(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='#1d4ed8' "
    "stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M12 15V4'/><path d='M7.5 8.5L12 4l4.5 4.5'/>"
    "<path d='M4 14v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4'/></svg>"
)

BRAND_LOGO_SVG = (
    '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="32" height="32" rx="9" fill="#0f172a"/>'
    '<circle cx="9.5" cy="16" r="2.8" fill="#60a5fa"/>'
    '<circle cx="16.5" cy="10" r="2.8" fill="#93c5fd"/>'
    '<circle cx="22.5" cy="18.5" r="3.2" fill="#f59e0b"/>'
    '<path d="M11.6 14.2L14.5 11.7M18.4 12.1L20.8 15.9M12.2 16.6L19.4 18.1" '
    'stroke="#e2e8f0" stroke-width="1.8" stroke-linecap="round"/>'
    "</svg>"
)

APP_CSS = """
<style>
  header[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.0);
    height: 0;
  }
  .block-container {
    padding-top: 1.6rem;
    padding-left: 2.2rem;
    padding-right: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1280px;
  }
  /* Bordered containers: soft white cards */
  div[data-testid="stVerticalBlockBorderWrapper"],
  div[data-testid="stVerticalBlock"][class*="st-key-card"] {
    border-radius: 16px;
  }

  /* ---------- Top bar ---------- */
  .cg-topbar { display: flex; align-items: center; gap: 11px; }
  .cg-wordmark { font-size: 1.18rem; font-weight: 800; letter-spacing: -0.02em; color: #0f172a; line-height: 1.1; }
  .cg-tagline { font-size: 0.84rem; color: #64748b; line-height: 1.2; }

  /* ---------- Landing ---------- */
  .cg-hero-eyebrow {
    display: inline-flex; align-items: center; gap: 6px;
    background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe;
    font-size: 12.5px; font-weight: 650; padding: 4px 11px; border-radius: 999px;
    margin: 18px 0 12px 0;
  }
  .cg-hero-title {
    font-size: clamp(2rem, 3.6vw, 2.75rem); font-weight: 800; letter-spacing: -0.035em;
    line-height: 1.08; color: #0f172a; margin: 0 0 12px 0; text-wrap: balance;
  }
  .cg-hero-sub {
    font-size: 1.06rem; line-height: 1.55; color: #475569; margin: 0 0 22px 0; max-width: 640px; text-wrap: pretty;
  }
  .st-key-upload_card {
    background: #ffffff;
    border: 1px solid #dbe3ee;
    border-radius: 18px;
    padding: 18px 18px 8px 18px;
    box-shadow: 0 10px 30px -12px rgba(15, 23, 42, 0.18), 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .cg-card-label { font-size: 13px; font-weight: 700; color: #0f172a; margin: 2px 0 8px 2px; }
  .st-key-upload_card [data-testid="stFileUploaderDropzone"] {
    min-height: 176px;
    border: 2px dashed #93c5fd;
    background: #f8fbff;
    border-radius: 14px;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
    padding: 18px 12px; text-align: center;
    transition: all 0.15s ease;
  }
  .st-key-upload_card [data-testid="stFileUploaderDropzone"]:hover {
    border-color: #1d4ed8; background: #eff6ff;
  }
  .st-key-upload_card [data-testid="stFileUploaderDropzone"]::before {
    content: "Drag and drop your PDF here";
    display: block; font-size: 15.5px; font-weight: 700; color: #0f172a;
    padding-top: 42px;
    background: url("__UPLOAD_ICON__") no-repeat center top / 34px 34px;
  }
  .st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"] span { display: none; }
  .st-key-upload_card [data-testid="stFileUploaderDropzoneInstructions"]::after {
    content: "PDF up to 400 pages (50 MB)";
    font-size: 12.5px; color: #64748b;
  }
  .st-key-sample_row [data-testid="stMarkdown"],
  .st-key-sample_row [data-testid="stMarkdownContainer"],
  div[class*="st-key-donerow_"] [data-testid="stMarkdown"],
  div[class*="st-key-donerow_"] [data-testid="stMarkdownContainer"] { margin: 0 !important; }
  .st-key-sample_row .cg-hint { margin: 0 !important; }
  div[class*="st-key-actions_"] { padding-left: 40px; }
  .cg-or {
    display: flex; align-items: center; gap: 12px; color: #94a3b8;
    font-size: 12.5px; font-weight: 600; margin: 4px 0 8px 0;
  }
  .cg-or::before, .cg-or::after { content: ""; flex: 1; height: 1px; background: #e2e8f0; }
  .cg-preview-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 18px;
    padding: 16px 18px 14px 18px; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  }
  .cg-preview-label { font-size: 12px; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; }
  .cg-preview-caption { font-size: 13px; color: #475569; line-height: 1.5; margin-top: 8px; }
  .cg-how {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 30px 0 10px 0;
  }
  @media (max-width: 760px) { .cg-how { grid-template-columns: 1fr; } }
  .cg-how-item {
    display: flex; gap: 12px; align-items: flex-start; background: #f8fafc;
    border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px 16px;
  }
  .cg-how-icon {
    flex: 0 0 auto; width: 40px; height: 40px; border-radius: 11px; background: #ffffff;
    border: 1px solid #dbeafe; display: flex; align-items: center; justify-content: center;
  }
  .cg-how-title { font-weight: 700; color: #0f172a; font-size: 14.5px; margin-bottom: 2px; }
  .cg-how-text { color: #475569; font-size: 13px; line-height: 1.45; }

  /* ---------- Workspace ---------- */
  .st-key-new_doc button {
    border: 1.5px solid #1d4ed8 !important; color: #1d4ed8 !important; font-weight: 650 !important;
    background: #ffffff !important;
  }
  .st-key-new_doc button:hover { background: #eff6ff !important; }
  .cg-doc {
    margin: 14px 0 18px 0; padding: 0 2px;
  }
  .cg-doc-eyebrow { font-size: 12.5px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: #64748b; margin-bottom: 6px; }
  .cg-doc-title { font-size: 1.85rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.2; color: #0f172a; margin: 0 0 8px 0; }
  .cg-doc-thesis { font-size: 17px; line-height: 1.65; color: #334155; margin: 0 0 12px 0; max-width: 860px; }
  .cg-doc-facts { display: flex; flex-wrap: wrap; gap: 8px 10px; align-items: center; font-size: 14px; color: #334155; }
  .cg-fact { background: #f1f5f9; border-radius: 999px; padding: 4px 12px; font-weight: 600; }
  .cg-fact-ok { background: #ecfdf5; color: #166534; }
  .cg-doc-link { font-weight: 650; color: #1d4ed8; text-decoration: none; margin-left: 4px; }
  .cg-doc-link:hover { text-decoration: underline; }

  .cg-section { display: flex; align-items: center; gap: 12px; margin: 34px 0 12px 0; }
  .cg-num {
    width: 30px; height: 30px; border-radius: 999px; background: #1d4ed8; color: #ffffff;
    font-size: 14.5px; font-weight: 750; display: inline-flex; align-items: center; justify-content: center;
  }
  .cg-sec-title { font-size: 1.4rem; font-weight: 750; color: #0f172a; letter-spacing: -0.01em; }
  .cg-sec-hint { font-size: 15px; color: #64748b; }

  /* Readable labels and controls in the workspace */
  .st-key-plan_card [data-testid="stWidgetLabel"] p,
  .st-key-plan_card [data-testid="stWidgetLabel"] label { font-size: 16px !important; font-weight: 600; color: #0f172a; }
  .st-key-plan_card [data-testid="stButtonGroup"] button p { font-size: 15.5px !important; }
  .st-key-plan_card [data-testid="stExpander"] summary p { font-size: 16px !important; }
  .st-key-plan_card [data-testid="stRadio"] label p { font-size: 16px !important; line-height: 1.5; }
  .st-key-plan_card [data-testid="stMarkdownContainer"] p { font-size: 16px; line-height: 1.6; }
  div[class*="st-key-upnext_"] button p, div[class*="st-key-stepcard_"] button p { font-size: 15.5px !important; }
  div[class*="st-key-stepcard_"] [data-testid="stExpander"] summary p { font-size: 15px !important; color: #334155; }
  .st-key-feedback_box summary p { font-size: 16px !important; }
  .st-key-feedback_box [data-testid="stWidgetLabel"] p { font-size: 15.5px !important; }

  .cg-goal-desc { font-size: 16px; line-height: 1.55; color: #334155; margin: 6px 0 4px 2px; }
  .cg-hint { font-size: 15.5px; line-height: 1.5; color: #475569; margin-top: 4px; }
  .cg-hint b { color: #0f172a; }
  .st-key-infer_box {
    background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 14px; padding: 14px 16px 12px 16px; margin: 6px 0 4px 0;
  }
  .cg-infer-text { font-size: 16px; line-height: 1.6; color: #14532d; }

  .cg-route {
    display: grid; grid-template-columns: minmax(190px, 0.9fr) 2.2fr; gap: 24px; align-items: center;
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px 22px; margin-bottom: 14px;
  }
  @media (max-width: 760px) { .cg-route { grid-template-columns: 1fr; } }
  .cg-route-big { font-size: 1.75rem; font-weight: 800; color: #0f172a; letter-spacing: -0.02em; line-height: 1.15; }
  .cg-route-sub { font-size: 15px; color: #475569; margin-top: 4px; }
  .cg-bar-row { display: grid; grid-template-columns: 136px 1fr 70px; align-items: center; gap: 12px; margin: 6px 0; font-size: 15px; color: #334155; }
  .cg-track { height: 10px; background: #eef2f7; border-radius: 999px; overflow: hidden; }
  .cg-fill-all { height: 100%; background: #94a3b8; border-radius: 999px; }
  .cg-fill-route { height: 100%; background: #1d4ed8; border-radius: 999px; }
  .cg-save { display: inline-block; background: #dcfce7; color: #166534; font-size: 14px; font-weight: 700; padding: 4px 12px; border-radius: 999px; margin-top: 8px; }

  .cg-progress-text { font-size: 16px; color: #334155; margin-bottom: 6px; }
  .cg-dl-label { font-size: 14px; font-weight: 600; color: #64748b; margin: 0 0 6px 2px; }
  .cg-step-head { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-bottom: 8px; }
  .cg-step-num {
    width: 32px; height: 32px; border-radius: 999px; background: #eff6ff; color: #1d4ed8; border: 1.5px solid #93c5fd;
    font-weight: 750; font-size: 15px; display: inline-flex; align-items: center; justify-content: center;
  }
  .cg-step-num-next { background: #1d4ed8; color: #ffffff; border-color: #1d4ed8; }
  .cg-step-title { font-size: 1.3rem; font-weight: 750; color: #0f172a; }
  .cg-chip { font-size: 13px; font-weight: 700; padding: 3px 11px; border-radius: 999px; }
  .cg-chip-next { background: #1d4ed8; color: #ffffff; }
  .cg-chip-goal { background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }
  .cg-step-min { margin-left: auto; font-size: 15px; font-weight: 650; color: #64748b; }
  .cg-step-summary { font-size: 17.5px; line-height: 1.7; color: #1e293b; margin: 2px 0 14px 44px; max-width: 860px; }
  .cg-practice {
    background: #f8fafc; border: 1px solid #e2e8f0; border-left: 3px solid #2563eb; border-radius: 0 10px 10px 0;
    padding: 12px 16px; margin: 0 0 14px 44px; font-size: 16.5px; color: #1e293b; line-height: 1.65; max-width: 860px;
  }
  .cg-quote {
    font-size: 16px; color: #475569; font-style: italic; padding-left: 14px; border-left: 3px solid #cbd5e1;
    margin: 0 0 12px 44px; line-height: 1.65; max-width: 860px;
  }
  .cg-quote a { color: #1d4ed8; font-style: normal; font-weight: 650; text-decoration: none; }
  .cg-quote-src { font-style: normal; color: #64748b; font-size: 15px; white-space: nowrap; }
  div[class*="st-key-actions_"] { padding-left: 44px; }
  div[class*="st-key-more_"] { margin-left: 44px; max-width: 860px; }
  .cg-done-row { display: flex; align-items: center; gap: 12px; font-size: 16px; color: #334155; }
  .cg-done-check {
    width: 28px; height: 28px; border-radius: 999px; background: #15803d; color: #ffffff; font-weight: 800;
    display: inline-flex; align-items: center; justify-content: center; font-size: 14px;
  }
  .cg-done-title { text-decoration: line-through; text-decoration-color: #94a3b8; color: #475569; font-weight: 600; }
  div[class*="st-key-upnext_"] {
    border: 2px solid #1d4ed8 !important;
    box-shadow: 0 8px 24px -14px rgba(29, 78, 216, 0.55);
    padding: 8px 6px !important;
  }
  div[class*="st-key-stepcard_"] { padding: 4px 6px !important; }
  .cg-finish {
    background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 100%); border: 1px solid #bbf7d0; border-radius: 16px;
    padding: 18px 22px; margin: 8px 0 12px 0;
  }
  .cg-finish-title { font-size: 1.3rem; font-weight: 800; color: #14532d; margin-bottom: 4px; }
  .cg-finish-text { font-size: 16.5px; line-height: 1.6; color: #166534; }
  .cg-footer-note { font-size: 13.5px; color: #64748b; margin-top: 8px; }
  .cg-sec-title { white-space: nowrap; }

  /* ---------- Small screens ---------- */
  @media (max-width: 640px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
    .st-key-goal_key div[role="radiogroup"] { flex-wrap: wrap; row-gap: 6px; }
    .cg-section { flex-wrap: wrap; row-gap: 2px; }
    .cg-sec-hint { flex-basis: 100%; padding-left: 36px; }
    .cg-step-summary, .cg-practice, .cg-quote { margin-left: 0; }
    div[class*="st-key-actions_"], div[class*="st-key-more_"] { padding-left: 0; margin-left: 0; }
    .cg-doc-title { font-size: 1.45rem; }
    .cg-step-summary { font-size: 17px; }
  }
</style>
""".replace("__UPLOAD_ICON__", _UPLOAD_ICON_URI)


def topbar_html(tagline: str = "Learn any document in the right order") -> str:
    tagline_html = f'<div class="cg-tagline">{html.escape(tagline)}</div>' if tagline else ""
    return (
        f'<div class="cg-topbar">{BRAND_LOGO_SVG}'
        f'<div><div class="cg-wordmark">ConceptGPS</div>{tagline_html}</div></div>'
    )


def landing_hero_html() -> str:
    return (
        '<div class="cg-hero-eyebrow">For students and busy readers &middot; No sign-up needed</div>'
        '<div class="cg-hero-title">Learn any document<br/>in the right order</div>'
        '<div class="cg-hero-sub">Upload a PDF or paste an article or YouTube link. ConceptGPS pulls out the key ideas, '
        "shows which ones build on which, and gives you a study route that fits the time you have.</div>"
    )


def landing_preview_html() -> str:
    """A small, honest illustration of what the reader gets: a concept map with a highlighted route."""

    def node(x: int, y: int, lines: list[str], kind: str, badge: str = "") -> str:
        styles = {
            "route": ("#eff6ff", "#1d4ed8", "#1d4ed8", "#1e3a8a", "2.2"),
            "known": ("#f0fdf4", "#15803d", "#15803d", "#14532d", "1.6"),
            "later": ("#f8fafc", "#cbd5e1", "#94a3b8", "#334155", "1.4"),
        }
        fill, border, stripe, ink, sw = styles[kind]
        w, h = 148, 54
        text_svg = ""
        if len(lines) == 1:
            text_svg = f'<text x="{x + 14}" y="{y + 32}" font-size="12.5" font-weight="700" fill="{ink}">{html.escape(lines[0])}</text>'
        else:
            text_svg = (
                f'<text x="{x + 14}" y="{y + 24}" font-size="12.5" font-weight="700" fill="{ink}">{html.escape(lines[0])}</text>'
                f'<text x="{x + 14}" y="{y + 40}" font-size="12.5" font-weight="700" fill="{ink}">{html.escape(lines[1])}</text>'
            )
        badge_svg = ""
        if badge and kind == "route":
            badge_svg = (
                f'<rect x="{x + w - 30}" y="{y - 9}" width="28" height="18" rx="9" fill="#1d4ed8"/>'
                f'<text x="{x + w - 16}" y="{y + 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#fff">{badge}</text>'
            )
        elif kind == "known":
            badge_svg = (
                f'<circle cx="{x + w - 12}" cy="{y}" r="9" fill="#15803d"/>'
                f'<path d="M{x + w - 16} {y}l3 3 5-6" stroke="#fff" stroke-width="2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="11" fill="{fill}" stroke="{border}" stroke-width="{sw}"/>'
            f'<rect x="{x + 1}" y="{y + 9}" width="4" height="{h - 18}" rx="2" fill="{stripe}"/>'
            f"{text_svg}{badge_svg}"
        )

    def edge(d: str, color: str, width: str, marker: str) -> str:
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" marker-end="url(#{marker})"/>'

    svg = (
        '<svg viewBox="0 0 520 318" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" '
        'aria-label="Example concept map with a highlighted three-step route">'
        "<defs>"
        '<marker id="pv-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M0 1.5L8.5 5L0 8.5z" fill="#1d4ed8"/></marker>'
        '<marker id="pv-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        '<path d="M0 1.5L8.5 5L0 8.5z" fill="#94a3b8"/></marker>'
        "</defs>"
        + edge("M160 53 C 172 53, 172 96, 184 96", "#1d4ed8", "2.4", "pv-blue")
        + edge("M160 139 C 260 139, 260 106, 356 104", "#94a3b8", "1.6", "pv-gray")
        + edge("M334 96 L 356 96", "#1d4ed8", "2.4", "pv-blue")
        + edge("M160 225 C 260 225, 260 203, 356 203", "#94a3b8", "1.6", "pv-gray")
        + edge("M434 123 L 434 172", "#94a3b8", "1.6", "pv-gray")
        + node(12, 26, ["Inside vs. Outside", "View"], "route", "1")
        + node(12, 112, ["Schedule", "Anchoring"], "known")
        + node(12, 198, ["Silent Groupthink"], "later")
        + node(186, 69, ["Base-Rate", "Neglect"], "route", "2")
        + node(360, 69, ["The Planning", "Fallacy"], "route", "3")
        + node(360, 176, ["The Pre-Mortem"], "later")
        + '<text x="12" y="276" font-size="11.5" fill="#475569">Every idea</text>'
        '<rect x="96" y="268" width="356" height="9" rx="4.5" fill="#cbd5e1"/>'
        '<text x="512" y="276" text-anchor="end" font-size="11.5" font-weight="700" fill="#334155">19 min</text>'
        '<text x="12" y="300" font-size="11.5" font-weight="700" fill="#1d4ed8">Your route</text>'
        '<rect x="96" y="292" width="356" height="9" rx="4.5" fill="#eef2f7"/>'
        '<rect x="96" y="292" width="168" height="9" rx="4.5" fill="#1d4ed8"/>'
        '<text x="512" y="300" text-anchor="end" font-size="11.5" font-weight="700" fill="#1d4ed8">9 min</text>'
        "</svg>"
    )
    return (
        '<div class="cg-preview-card">'
        '<div class="cg-preview-label">What you get</div>'
        f"{svg}"
        '<div class="cg-preview-caption">Each box is a key idea from your document. Arrows show what to learn first. '
        "Blue boxes are your route, in order. Green means you already know it, so you skip it.</div>"
        "</div>"
    )


def how_it_works_html() -> str:
    icon_doc = (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1d4ed8" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"><path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5"/>'
        '<path d="M10 13h6M10 17h6"/></svg>'
    )
    icon_map = (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1d4ed8" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="7" r="2.6"/><circle cx="18" cy="7" r="2.6"/>'
        '<circle cx="12" cy="18" r="2.6"/><path d="M8.4 8.6l2.4 6.8M15.6 8.6l-2.4 6.8M8.6 7h6.8"/></svg>'
    )
    icon_route = (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#1d4ed8" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="19" r="2"/>'
        '<path d="M7 19h5a3.5 3.5 0 0 0 0-7H9a3.5 3.5 0 0 1 0-7h6"/><path d="M17 2.5v7"/><path d="M17 3h4l-1.3 1.8L21 6.6h-4"/></svg>'
    )
    items = [
        (icon_doc, "1. Add a document", "A PDF up to 400 pages, a web article, or a public YouTube video."),
        (icon_map, "2. See how ideas connect", "Every box is a key idea, linked to the exact quote or timestamp it came from."),
        (icon_route, "3. Follow your route", "Steps in the right order, sized to your time. Skip anything you already know."),
    ]
    cells = "".join(
        f'<div class="cg-how-item"><div class="cg-how-icon">{icon}</div>'
        f'<div><div class="cg-how-title">{title}</div><div class="cg-how-text">{text}</div></div></div>'
        for icon, title, text in items
    )
    return f'<div class="cg-how">{cells}</div>'


def section_html(num: int, title: str, hint: str = "") -> str:
    hint_html = f'<span class="cg-sec-hint">{html.escape(hint)}</span>' if hint else ""
    return (
        f'<div class="cg-section"><span class="cg-num">{num}</span>'
        f'<span class="cg-sec-title">{html.escape(title)}</span>{hint_html}</div>'
    )


def doc_header_html(
    source_label: str,
    title: str,
    thesis: str,
    facts: list[tuple[str, bool]],
    source_url: str = "",
    source_link_label: str = "",
) -> str:
    fact_html = "".join(
        f'<span class="cg-fact{" cg-fact-ok" if ok else ""}">{html.escape(text)}</span>' for text, ok in facts
    )
    link_html = (
        f'<a class="cg-doc-link" href="{html.escape(source_url)}" target="_blank" rel="noopener">'
        f"{html.escape(source_link_label)} &#8599;</a>"
        if source_url
        else ""
    )
    return (
        '<div class="cg-doc">'
        f'<div class="cg-doc-eyebrow">{html.escape(source_label)}</div>'
        f'<div class="cg-doc-title">{html.escape(title)}</div>'
        f'<div class="cg-doc-thesis">{html.escape(thesis)}</div>'
        f'<div class="cg-doc-facts">{fact_html}{link_html}</div>'
        "</div>"
    )


def route_summary_html(
    steps: int, route_minutes: int, all_minutes: int, all_ideas: int, goal_phrase: str, nothing_left: bool = True
) -> str:
    if steps == 0 and not nothing_left:
        return (
            '<div class="cg-route"><div><div class="cg-route-big">No step fits yet</div>'
            '<div class="cg-route-sub">Your next idea needs a little more time. Drag the time slider up.</div></div>'
            "<div></div></div>"
        )
    if steps == 0:
        return (
            '<div class="cg-route"><div><div class="cg-route-big">Nothing left to study</div>'
            f'<div class="cg-route-sub">You already know every idea needed to {html.escape(goal_phrase)}.</div></div>'
            "<div></div></div>"
        )
    route_pct = min(100, max(6, int(round(100.0 * route_minutes / max(all_minutes, 1)))))
    saved = max(0, all_minutes - route_minutes)
    save_html = (
        f'<span class="cg-save">Saves {saved} min, with every prerequisite in place</span>'
        if saved > 0
        else '<span class="cg-save">Every prerequisite in place</span>'
    )
    step_word = "step" if steps == 1 else "steps"
    return (
        '<div class="cg-route">'
        f'<div><div class="cg-route-big">{steps} {step_word} &middot; {route_minutes} min</div>'
        f'<div class="cg-route-sub">to {html.escape(goal_phrase)}</div></div>'
        "<div>"
        f'<div class="cg-bar-row"><span>Every idea (est.)</span><div class="cg-track"><div class="cg-fill-all" style="width:100%"></div></div>'
        f"<span><b>{all_minutes} min</b></span></div>"
        f'<div class="cg-bar-row"><span><b style="color:#1d4ed8">Your route</b></span><div class="cg-track">'
        f'<div class="cg-fill-route" style="width:{route_pct}%"></div></div><span><b style="color:#1d4ed8">{route_minutes} min</b></span></div>'
        f"{save_html}"
        "</div></div>"
    )


def step_header_html(step_num: int, title: str, minutes: int, up_next: bool, is_goal: bool) -> str:
    num_cls = "cg-step-num cg-step-num-next" if up_next else "cg-step-num"
    chips = ""
    if up_next:
        chips += '<span class="cg-chip cg-chip-next">Up next</span>'
    if is_goal:
        chips += '<span class="cg-chip cg-chip-goal">Your goal</span>'
    return (
        f'<div class="cg-step-head"><span class="{num_cls}">{step_num}</span>'
        f'<span class="cg-step-title">{html.escape(title)}</span>{chips}'
        f'<span class="cg-step-min">{minutes} min</span></div>'
    )


def done_row_html(step_num: int, title: str, minutes: int) -> str:
    return (
        f'<div class="cg-done-row"><span class="cg-done-check">&#10003;</span>'
        f'<span style="color:#64748b;font-weight:650;">Step {step_num}</span>'
        f'<span class="cg-done-title">{html.escape(title)}</span>'
        f'<span style="color:#94a3b8;">{minutes} min</span></div>'
    )


def finish_html(steps: int, minutes: int) -> str:
    idea_word = "idea" if steps == 1 else "ideas"
    return (
        '<div class="cg-finish"><div class="cg-finish-title">Route complete</div>'
        f'<div class="cg-finish-text">You worked through {steps} key {idea_word} in about {minutes} minutes, '
        "with every prerequisite in the right order.</div></div>"
    )
