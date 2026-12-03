"""ConceptGPS — Interactive Diagnostic & Goal-Driven Mental Map (Streamlit App)."""

from __future__ import annotations

import hmac
import html
import os
import time

import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

from cs221_engine import (
    MASTERY_THRESHOLD,
    build_nx_dag,
    compute_exact_marginals,
    goal_weights,
    plan_reading_path,
    rank_diagnostic_questions,
)
from graph_builder import (
    DEFAULT_GEMINI_MODEL,
    extract_concept_graph,
    extract_concept_graph_from_youtube,
    load_demo_graph,
)
from ingest import (
    canonical_youtube_url,
    ingest_pasted_text,
    ingest_pdf_bytes,
    ingest_url,
    timestamp_to_seconds,
)
from study_store import load_all_responses, responses_to_csv, save_response
from viz import build_study_notes_markdown, recommended_iframe_height, render_concept_dag_html

st.set_page_config(
    page_title="ConceptGPS",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Inline geometric compass-node brand emblem (zero external assets)
BRAND_LOGO_SVG = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect width="32" height="32" rx="9" fill="#0f172a"/>'
    '<circle cx="9.5" cy="16" r="2.8" fill="#60a5fa"/>'
    '<circle cx="16.5" cy="10" r="2.8" fill="#93c5fd"/>'
    '<circle cx="22.5" cy="18.5" r="3.2" fill="#f59e0b"/>'
    '<path d="M11.6 14.2L14.5 11.7M18.4 12.1L20.8 15.9M12.2 16.6L19.4 18.1" '
    'stroke="#e2e8f0" stroke-width="1.8" stroke-linecap="round"/>'
    '</svg>'
)


def _inject_styles() -> None:
    """Applies clean, distraction-free editorial styling."""
    st.markdown(
        """
        <style>
          header[data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(6px);
            height: 2.3rem;
          }
          .block-container {
            padding-top: 2.1rem;
            padding-left: 2.1rem;
            padding-right: 2.1rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
          }
          div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
          }
          div[data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 8px;
            margin-top: 4px;
            margin-bottom: 10px;
          }
          div[data-baseweb="tab-highlight"] {
            display: none;
          }
          button[data-baseweb="tab"] {
            height: 36px;
            padding: 0 16px;
            border-radius: 9999px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            color: #475569;
            font-weight: 600;
            font-size: 14px;
          }
          button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #eff6ff;
            border-color: #93c5fd;
            color: #1d4ed8;
          }
          .cg-topbar {
            display: flex;
            align-items: center;
            gap: 11px;
            margin-bottom: 2px;
          }
          .cg-wordmark {
            font-size: 1.2rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #0f172a;
          }
          .cg-tagline {
            font-size: 0.88rem;
            color: #64748b;
          }
          .cg-hero {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 16px 20px 14px 20px;
            margin: 6px 0 12px 0;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
          }
          .cg-eyebrow-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            margin-bottom: 7px;
          }
          .cg-meta-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            background: #f1f5f9;
            color: #334155;
            font-size: 12px;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
          }
          .cg-goal-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            background: #eff6ff;
            color: #1d4ed8;
            border: 1px solid #bfdbfe;
            font-size: 12px;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
          }
          .cg-status-cal {
            background: #f0fdf4;
            color: #15803d;
            border: 1px solid #bbf7d0;
          }
          .cg-source-link {
            margin-left: auto;
            font-size: 12.5px;
            font-weight: 600;
            color: #1d4ed8;
            text-decoration: none;
          }
          .cg-source-link:hover { text-decoration: underline; }
          .cg-doc-title {
            font-size: 1.5rem;
            font-weight: 750;
            letter-spacing: -0.025em;
            line-height: 1.25;
            color: #0f172a;
            margin: 0 0 4px 0;
          }
          .cg-doc-thesis {
            font-size: 0.93rem;
            line-height: 1.5;
            color: #475569;
            margin: 0 0 12px 0;
          }
          .cg-compare-strip {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 12px;
          }
          .cg-compare-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            font-size: 12px;
            font-weight: 600;
            color: #475569;
            margin-bottom: 7px;
            gap: 8px;
          }
          .cg-save-pill {
            background: #dcfce7;
            color: #166534;
            font-size: 11.5px;
            font-weight: 700;
            padding: 2px 9px;
            border-radius: 999px;
          }
          .cg-bar-row {
            display: grid;
            grid-template-columns: 140px 1fr 120px;
            align-items: center;
            gap: 10px;
            margin: 4px 0;
            font-size: 12px;
            color: #334155;
          }
          @media (max-width: 680px) {
            .cg-bar-row { grid-template-columns: 110px 1fr 90px; }
          }
          .cg-track {
            height: 8px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
          }
          .cg-fill-lin {
            height: 100%;
            background: #94a3b8;
            border-radius: 999px;
          }
          .cg-fill-gps {
            height: 100%;
            background: linear-gradient(90deg, #2563eb, #1d4ed8);
            border-radius: 999px;
          }
          .cg-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
          }
          @media (max-width: 780px) {
            .cg-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
          }
          .cg-kpi-item {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 8px 12px;
          }
          .cg-kpi-label {
            font-size: 11px;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 2px;
          }
          .cg-kpi-val {
            font-size: 1.25rem;
            font-weight: 750;
            color: #0f172a;
            line-height: 1.2;
          }
          .cg-kpi-sub {
            font-size: 12px;
            color: #475569;
            margin-top: 2px;
          }
          .cg-trail-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 6px;
            padding: 8px 12px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            margin: 6px 0 12px 0;
            font-size: 12.5px;
            color: #334155;
          }
          .cg-trail-chip {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            color: #1e3a8a;
            font-weight: 600;
            padding: 2px 9px;
            border-radius: 999px;
          }
          .cg-step-head {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            margin-bottom: 6px;
          }
          .cg-step-badge {
            background: #1d4ed8;
            color: #ffffff;
            font-size: 12px;
            font-weight: 700;
            padding: 2px 10px;
            border-radius: 999px;
          }
          .cg-step-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
          }
          .cg-step-meta {
            margin-left: auto;
            font-size: 12.5px;
            font-weight: 600;
            color: #475569;
          }
          .cg-practice-box {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 3px solid #2563eb;
            border-radius: 0 8px 8px 0;
            padding: 8px 12px;
            margin: 8px 0;
            font-size: 13.5px;
            color: #1e293b;
          }
          .cg-quote-line {
            font-size: 13px;
            color: #475569;
            font-style: italic;
            padding-left: 10px;
            border-left: 2.5px solid #cbd5e1;
            margin: 6px 0 8px 0;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


_inject_styles()


def _init_state() -> None:
    defaults = {
        "extraction": None,
        "doc_seq": 0,
        "source_text": "",
        "source_type": "demo",
        "source_url": "",
        "cycles_broken": 0,
        "self_ratings": {},
        "quiz_answers": {},
        "last_feedback": None,
        "session_start": None,
        "gaps_caught": 0,
        "submitted_id": None,
        "budget_minutes": 10,
        "last_goal_signature": None,
        "goal_mode_select": "Get the big picture fast",
        "lock_time": False,
        "session_completed": [],
        "rating_backup": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_dynamic_widget_keys() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith(("choice_", "focus_target_", "known_pills_", "new_pills_")):
            del st.session_state[key]


def _sync_pill_widgets(extraction) -> None:
    """Aligns Personalize pill widget state cleanly with `self_ratings` before rendering."""
    doc_seq = int(st.session_state.get("doc_seq", 0))
    known_titles = [n.title for n in extraction.nodes if st.session_state.self_ratings.get(n.id) == "Know it"]
    new_titles = [n.title for n in extraction.nodes if st.session_state.self_ratings.get(n.id) == "New to me"]
    st.session_state[f"known_pills_{doc_seq}"] = known_titles
    st.session_state[f"new_pills_{doc_seq}"] = new_titles


def _reset_map(
    extraction,
    source_text: str,
    cycles_broken: int = 0,
    source_type: str = "demo",
    source_url: str = "",
) -> None:
    _clear_dynamic_widget_keys()
    st.session_state.extraction = extraction
    st.session_state.doc_seq = int(st.session_state.get("doc_seq", 0)) + 1
    st.session_state.source_text = source_text
    st.session_state.source_type = source_type
    st.session_state.source_url = source_url
    st.session_state.cycles_broken = cycles_broken
    st.session_state.self_ratings = {n.id: "Shaky" for n in extraction.nodes}
    st.session_state.quiz_answers = {}
    st.session_state.last_feedback = None
    st.session_state.session_start = time.time()
    st.session_state.gaps_caught = 0
    st.session_state.submitted_id = None
    st.session_state.last_goal_signature = None
    st.session_state.session_completed = []
    st.session_state.rating_backup = {}
    _sync_pill_widgets(extraction)


def _default_focus_node_id(extraction) -> str | None:
    """Chooses a substantive downstream concept by default when entering Focus mode."""
    if not extraction or not extraction.nodes:
        return None
    g = build_nx_dag(extraction)
    topo = list(nx.topological_sort(g))
    if not topo:
        return extraction.nodes[0].id
    depths: dict[str, int] = {}
    for nid in topo:
        preds = list(g.predecessors(nid))
        depths[nid] = 0 if not preds else max(depths[p] + 1 for p in preds)
    max_d = max(depths.values(), default=0)
    node_map = {n.id: n for n in extraction.nodes}
    ranked = sorted(
        topo,
        key=lambda nid: (
            1 <= depths[nid] < max_d,
            depths[nid] >= 1,
            node_map[nid].importance,
            depths[nid],
        ),
        reverse=True,
    )
    return ranked[0]


def _focus_chain_minutes(extraction, marginals: dict[str, float], focus_node_id: str | None) -> tuple[int, list[str]]:
    if not extraction or not focus_node_id:
        return 0, []
    g = build_nx_dag(extraction)
    if focus_node_id not in g:
        return 0, []
    node_map = {n.id: n for n in extraction.nodes}
    req_set = nx.ancestors(g, focus_node_id) | {focus_node_id}
    topo_req = [
        nid
        for nid in nx.topological_sort(g)
        if nid in req_set and marginals.get(nid, 0.5) < MASTERY_THRESHOLD
    ]
    if not topo_req:
        topo_req = [nid for nid in nx.topological_sort(g) if nid in req_set]
    mins = sum(node_map[nid].read_minutes for nid in topo_req)
    return mins, topo_req


def _recommended_budget_for_goal(
    extraction,
    marginals: dict[str, float],
    goal_mode: str,
    focus_node_id: str | None,
) -> int:
    unmastered = [n for n in extraction.nodes if marginals.get(n.id, 0.5) < MASTERY_THRESHOLD]
    pool = unmastered if unmastered else extraction.nodes
    total_min = sum(n.read_minutes for n in pool)
    if goal_mode == "Learn it thoroughly":
        return max(4, total_min)
    if goal_mode == "Focus on one specific idea" and focus_node_id:
        chain_min, _ = _focus_chain_minutes(extraction, marginals, focus_node_id)
        return max(4, chain_min)
    return max(6, min(14, int(round(total_min * 0.52))))


def _resolve_secret(candidate_names: tuple[str, ...]) -> str:
    """Loads a secret from environment variables or Streamlit Secrets (top-level or nested)."""
    for name in candidate_names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    try:
        for name in candidate_names:
            if name in st.secrets:
                val = str(st.secrets[name]).strip()
                if val:
                    return val
        for section in st.secrets.values():
            if hasattr(section, "get"):
                for name in candidate_names:
                    val = str(section.get(name, "")).strip()
                    if val:
                        return val
    except Exception:
        pass
    return ""


def _resolve_api_key() -> str:
    return _resolve_secret(("GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY", "google_api_key", "API_KEY"))


def _resolve_admin_code() -> str:
    return _resolve_secret(("ADMIN_CODE", "admin_code", "RESEARCHER_PASSCODE", "researcher_passcode"))


def _render_researcher_view() -> None:
    """Private researcher dashboard shown only at `?admin=1` with a private server-side passcode."""
    st.title("ConceptGPS — Researcher Dashboard")
    if st.button("Back to Participant App"):
        st.query_params.clear()
        st.rerun()

    expected_code = _resolve_admin_code()
    if not expected_code:
        st.warning(
            "Researcher access is locked until you set a private passcode. "
            "Open Streamlit Cloud → **Manage app → Settings → Secrets** and add:\n\n"
            '`ADMIN_CODE = "your-private-passcode"`\n\n'
            "(For local Cloudtop runs, add `ADMIN_CODE=...` to `.env.local`.)"
        )
        return

    entered_code = st.text_input("Enter your private researcher passcode", type="password", key="admin_passcode")
    if not entered_code:
        st.caption("This page is hidden from regular participants and requires your private `ADMIN_CODE` secret.")
        return
    if not hmac.compare_digest(entered_code.strip(), expected_code):
        st.error("Incorrect passcode.")
        return

    try:
        secrets_obj = st.secrets
    except Exception:
        secrets_obj = None

    all_rows = load_all_responses(st_secrets=secrets_obj, include_remote=True)
    if st.button("Refresh Responses"):
        st.rerun()

    if not all_rows:
        st.info("No participant submissions yet. Share your public app link (without `?admin=1`) and check back here.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Participants", len(all_rows))
    avg_help = sum(float(r.get("helpfulness_rating") or 0) for r in all_rows) / len(all_rows)
    k2.metric("Avg Usefulness", f"{avg_help:.1f} / 5")
    avg_base = sum(float(r.get("baseline_usual_minutes") or 0) for r in all_rows) / len(all_rows)
    avg_app = sum(float(r.get("elapsed_seconds") or 0) for r in all_rows) / (60.0 * len(all_rows))
    base_str = f"{avg_base / 60:.1f}h" if avg_base >= 60 else f"{avg_base:.0f}m"
    k3.metric("Usual vs. App Time", f"{base_str} vs {avg_app:.1f}m")
    gaps_yes = sum(1 for r in all_rows if r.get("found_prereq_gap") == "Yes")
    k4.metric("Reported Gap", f"{gaps_yes} / {len(all_rows)}")

    st.dataframe(all_rows, use_container_width=True)
    st.download_button(
        "Download All Responses CSV",
        data=responses_to_csv(all_rows),
        file_name="conceptgps_all_study_responses.csv",
        mime="text/csv",
        type="primary",
    )


def _friendly_error(exc: Exception, is_youtube: bool = False) -> str:
    msg = str(exc)
    if "API_KEY_INVALID" in msg or "API key not valid" in msg:
        return (
            "The server's Gemini API key was rejected (expired or invalid). "
            "App owner: update `GEMINI_API_KEY` in Streamlit Cloud → Settings → Secrets."
        )
    if is_youtube:
        return (
            "Could not process that YouTube video. Please check that the video is public "
            "(not private, members-only, or age-restricted) and try again. "
            f"(Details: {msg})"
        )
    return f"Could not build map: {msg}"


_init_state()

if str(st.query_params.get("admin", "")).strip().lower() in ("1", "true", "yes"):
    _render_researcher_view()
    st.stop()

if st.session_state.extraction is None:
    demo_ext, demo_text = load_demo_graph()
    _reset_map(demo_ext, demo_text, cycles_broken=0, source_type="demo")

ext = st.session_state.extraction
marginals_pre = compute_exact_marginals(ext, st.session_state.self_ratings, st.session_state.quiz_answers)
dag_graph = build_nx_dag(ext)
topo_order = list(nx.topological_sort(dag_graph))
node_by_id = {n.id: n for n in ext.nodes}
api_key = _resolve_api_key()
model_name = DEFAULT_GEMINI_MODEL

# ---------------------------------------------------------------------------
# Top Bar: Brand Identity + Clean Content Switcher Popover (Full Canvas Width)
# ---------------------------------------------------------------------------
top_left, top_right = st.columns([3.4, 1.3], vertical_alignment="center")
with top_left:
    st.markdown(
        f'<div class="cg-topbar">'
        f'  {BRAND_LOGO_SVG}'
        f'  <div>'
        f'    <div class="cg-wordmark">ConceptGPS</div>'
        f'    <div class="cg-tagline">Turn dense PDFs, web articles, and YouTube talks into a prerequisite study path</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with top_right:
    with st.popover("Load PDF, Link, or Video", use_container_width=True):
        st.markdown("**Choose what to map**")
        if hasattr(st, "segmented_control"):
            input_mode = st.segmented_control(
                "Input source",
                ["PDF", "Link / Video", "Text"],
                default="PDF",
                label_visibility="collapsed",
            ) or "PDF"
        else:
            input_mode = st.radio(
                "Input source",
                ["PDF", "Link / Video", "Text"],
                index=0,
                horizontal=True,
                label_visibility="collapsed",
            )

        if input_mode == "PDF":
            uploaded = st.file_uploader("Upload a PDF (up to 400 pages / 50 MB)", type=["pdf"])
            if st.button("Build My Map", type="primary", use_container_width=True, key="btn_pdf"):
                if not api_key:
                    st.error("Server API key is not configured yet in Secrets (`GEMINI_API_KEY`).")
                elif not uploaded:
                    st.error("Upload a PDF file first.")
                else:
                    with st.spinner("Reading PDF and mapping key ideas (~6-15s)..."):
                        try:
                            doc = ingest_pdf_bytes(uploaded.read(), uploaded.name)
                            new_ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                            _reset_map(new_ext, doc.full_text, cycles, source_type="pdf")
                            st.rerun()
                        except Exception as exc:
                            st.error(_friendly_error(exc))

        elif input_mode == "Link / Video":
            url = st.text_input(
                "Web article or YouTube link",
                placeholder="https://www.youtube.com/watch?v=... or article URL",
            )
            st.caption("Works with public web pages and public YouTube videos.")
            if st.button("Build My Map", type="primary", use_container_width=True, key="btn_url"):
                if not api_key:
                    st.error("Server API key is not configured yet in Secrets (`GEMINI_API_KEY`).")
                elif not url.strip():
                    st.error("Paste an article or YouTube link first.")
                else:
                    yt_url = canonical_youtube_url(url)
                    if yt_url:
                        with st.spinner("Watching YouTube video and mapping key ideas (~12-20s)..."):
                            try:
                                new_ext, cycles = extract_concept_graph_from_youtube(yt_url, api_key, model_name)
                                _reset_map(new_ext, "", cycles, source_type="youtube", source_url=yt_url)
                                st.rerun()
                            except Exception as exc:
                                st.error(_friendly_error(exc, is_youtube=True))
                    else:
                        with st.spinner("Reading web page and mapping key ideas (~6-10s)..."):
                            try:
                                doc = ingest_url(url)
                                new_ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                                _reset_map(new_ext, doc.full_text, cycles, source_type="url", source_url=url.strip())
                                st.rerun()
                            except Exception as exc:
                                st.error(_friendly_error(exc))

        else:
            pasted_title = st.text_input("Title (optional)", value="My Reading")
            pasted = st.text_area("Paste text or transcript", height=130)
            if st.button("Build My Map", type="primary", use_container_width=True, key="btn_text"):
                if not api_key:
                    st.error("Server API key is not configured yet in Secrets (`GEMINI_API_KEY`).")
                else:
                    yt_inline = canonical_youtube_url(pasted) if len(pasted.split()) == 1 else None
                    if yt_inline:
                        with st.spinner("Watching YouTube video and mapping key ideas (~12-20s)..."):
                            try:
                                new_ext, cycles = extract_concept_graph_from_youtube(yt_inline, api_key, model_name)
                                _reset_map(new_ext, "", cycles, source_type="youtube", source_url=yt_inline)
                                st.rerun()
                            except Exception as exc:
                                st.error(_friendly_error(exc, is_youtube=True))
                    else:
                        with st.spinner("Mapping key ideas (~6s)..."):
                            try:
                                doc = ingest_pasted_text(pasted, pasted_title)
                                new_ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                                _reset_map(new_ext, doc.full_text, cycles, source_type="text")
                                st.rerun()
                            except Exception as exc:
                                st.error(_friendly_error(exc))

        if st.session_state.source_type != "demo":
            if st.button("Load Sample Reading", use_container_width=True):
                demo_ext, demo_text = load_demo_graph()
                _reset_map(demo_ext, demo_text, cycles_broken=0, source_type="demo")
                st.rerun()
        st.caption("Privacy: Uploaded files and links stay in memory for your session only.")

# ---------------------------------------------------------------------------
# Inline Goal & Time Controls (Positioned Right Where the User Looks)
# ---------------------------------------------------------------------------
total_doc_minutes = max(10, sum(n.read_minutes for n in ext.nodes))
slider_max = max(60, total_doc_minutes + 5)
calibrated = any(v != "Shaky" for v in st.session_state.self_ratings.values()) or bool(st.session_state.quiz_answers)

with st.container(border=True):
    goal_options = ["Get the big picture fast", "Learn it thoroughly", "Focus on one specific idea"]
    focus_node_id = None
    focus_chain_min = 0
    focus_chain_ids: list[str] = []

    preview_goal = st.session_state.get("goal_mode_select", "Get the big picture fast")
    if preview_goal == "Focus on one specific idea":
        c_goal, c_focus, c_time, c_lock = st.columns([1.4, 1.4, 1.5, 0.9], vertical_alignment="bottom")
    else:
        c_goal, c_time, c_lock = st.columns([1.6, 2.0, 1.0], vertical_alignment="bottom")
        c_focus = None

    with c_goal:
        goal_mode = st.selectbox(
            "Your learning goal",
            goal_options,
            key="goal_mode_select",
        )

    if goal_mode == "Focus on one specific idea":
        ordered_titles = [node_by_id[nid].title for nid in topo_order if nid in node_by_id]
        id_by_title = {node_by_id[nid].title: nid for nid in topo_order if nid in node_by_id}
        default_focus_id = _default_focus_node_id(ext)
        focus_key = f"focus_target_{st.session_state.doc_seq}"
        if focus_key not in st.session_state and default_focus_id in node_by_id:
            st.session_state[focus_key] = node_by_id[default_focus_id].title

        if c_focus is not None:
            with c_focus:
                chosen_title = st.selectbox("Target idea", ordered_titles, key=focus_key)
        else:
            chosen_title = st.session_state.get(focus_key, ordered_titles[0])
        focus_node_id = id_by_title[chosen_title]
        focus_chain_min, focus_chain_ids = _focus_chain_minutes(ext, marginals_pre, focus_node_id)

    rec_budget = _recommended_budget_for_goal(ext, marginals_pre, goal_mode, focus_node_id)
    goal_sig = (st.session_state.doc_seq, goal_mode, focus_node_id)
    if st.session_state.last_goal_signature != goal_sig:
        if not st.session_state.lock_time:
            st.session_state.budget_minutes = max(4, min(slider_max, rec_budget))
        st.session_state.last_goal_signature = goal_sig

    with c_lock:
        st.checkbox("Keep my time", key="lock_time", help="Keep your time slider fixed when switching goals")

    with c_time:
        st.session_state.budget_minutes = max(4, min(slider_max, int(st.session_state.budget_minutes)))
        budget_minutes = st.slider(
            "Time available (minutes)",
            min_value=4,
            max_value=slider_max,
            step=1,
            key="budget_minutes",
        )

    if st.session_state.lock_time and abs(budget_minutes - rec_budget) >= 2:
        hint_c, apply_c = st.columns([3.8, 1.1], vertical_alignment="center")
        with hint_c:
            st.caption(
                f"Time kept fixed at {budget_minutes} min. Suggested time for this goal: {rec_budget} min."
            )
        with apply_c:
            if st.button(f"Use {rec_budget} min", use_container_width=True):
                st.session_state.budget_minutes = max(4, min(slider_max, rec_budget))
                st.rerun()

# ---------------------------------------------------------------------------
# Compute Plan & Executive Hero + Visual Time-Comparison Strip
# ---------------------------------------------------------------------------
weights = goal_weights(ext, goal_mode=goal_mode, focus_node_id=focus_node_id)
marginals = marginals_pre
plan = plan_reading_path(ext, marginals, weights, budget_minutes=budget_minutes)

source_labels = {
    "demo": "Sample Reading",
    "pdf": "PDF Document",
    "url": "Web Article",
    "youtube": "YouTube Video",
    "text": "Pasted Text",
}
src_label = source_labels.get(st.session_state.source_type, "Reading")

if goal_mode == "Focus on one specific idea" and focus_node_id in node_by_id:
    goal_chip = f"Goal: Focus on {node_by_id[focus_node_id].title}"
elif goal_mode == "Learn it thoroughly":
    goal_chip = "Goal: Learn it thoroughly"
else:
    goal_chip = "Goal: Big picture fast"

cal_chip = (
    '<span class="cg-meta-pill cg-status-cal">Personalized to you</span>'
    if calibrated
    else '<span class="cg-meta-pill">Not yet personalized</span>'
)

source_link_html = ""
if st.session_state.source_url:
    lbl = "Open video ↗" if st.session_state.source_type == "youtube" else "Open source ↗"
    source_link_html = (
        f'<a class="cg-source-link" href="{html.escape(st.session_state.source_url)}" '
        f'target="_blank" rel="noopener">{lbl}</a>'
    )

verified_count = sum(1 for n in ext.nodes if n.quote_verified)
known_count = sum(1 for p in marginals.values() if p >= MASTERY_THRESHOLD)
saved_minutes = max(0, total_doc_minutes - plan.total_minutes)
gps_bar_pct = min(100, max(12, int(round(100.0 * plan.total_minutes / max(total_doc_minutes, 1)))))

if saved_minutes > 0:
    save_pill_html = f'<span class="cg-save-pill">Saves {saved_minutes} min &bull; 0 skipped basics</span>'
else:
    save_pill_html = '<span class="cg-save-pill">Full guided path &bull; 0 skipped basics</span>'

if calibrated:
    readiness_val = f"{known_count} of {len(ext.nodes)}"
    readiness_sub = f"{len(st.session_state.quiz_answers)} check-in answered" if st.session_state.quiz_answers else "updated from your ratings"
else:
    readiness_val = "Untested"
    readiness_sub = "Take check below to skip basics"

hero_html = (
    f'<div class="cg-hero">'
    f'  <div class="cg-eyebrow-row">'
    f'    <span class="cg-meta-pill">{html.escape(src_label)}</span>'
    f'    <span class="cg-goal-pill">{html.escape(goal_chip)}</span>'
    f'    {cal_chip}'
    f'    {source_link_html}'
    f'  </div>'
    f'  <div class="cg-doc-title">{html.escape(ext.doc_title)}</div>'
    f'  <div class="cg-doc-thesis">{html.escape(ext.doc_thesis)}</div>'
    f'  <div class="cg-compare-strip">'
    f'    <div class="cg-compare-head">'
    f'      <span>Time &amp; prerequisite comparison</span>'
    f'      {save_pill_html}'
    f'    </div>'
    f'    <div class="cg-bar-row">'
    f'      <span>Straight read</span>'
    f'      <div class="cg-track"><div class="cg-fill-lin" style="width:100%;"></div></div>'
    f'      <span><b>{total_doc_minutes} min</b> ({len(ext.nodes)} ideas)</span>'
    f'    </div>'
    f'    <div class="cg-bar-row">'
    f'      <span><b>Your ConceptGPS path</b></span>'
    f'      <div class="cg-track"><div class="cg-fill-gps" style="width:{gps_bar_pct}%;"></div></div>'
    f'      <span><b>{plan.total_minutes} min</b> ({len(plan.ordered_ids)} steps)</span>'
    f'    </div>'
    f'  </div>'
    f'  <div class="cg-kpi-grid">'
    f'    <div class="cg-kpi-item">'
    f'      <div class="cg-kpi-label">Key Ideas</div>'
    f'      <div class="cg-kpi-val">{len(ext.nodes)} ideas</div>'
    f'      <div class="cg-kpi-sub">{len(ext.edges)} prerequisite links</div>'
    f'    </div>'
    f'    <div class="cg-kpi-item">'
    f'      <div class="cg-kpi-label">Source Check</div>'
    f'      <div class="cg-kpi-val">{verified_count} of {len(ext.nodes)}</div>'
    f'      <div class="cg-kpi-sub">{"video timestamps" if st.session_state.source_type == "youtube" else "exact quotes verified"}</div>'
    f'    </div>'
    f'    <div class="cg-kpi-item">'
    f'      <div class="cg-kpi-label">Planned Steps</div>'
    f'      <div class="cg-kpi-val">{len(plan.ordered_ids)} steps</div>'
    f'      <div class="cg-kpi-sub">{plan.total_minutes} of {budget_minutes} min limit</div>'
    f'    </div>'
    f'    <div class="cg-kpi-item">'
    f'      <div class="cg-kpi-label">Your Familiarity</div>'
    f'      <div class="cg-kpi-val">{readiness_val}</div>'
    f'      <div class="cg-kpi-sub">{readiness_sub}</div>'
    f'    </div>'
    f'  </div>'
    f'</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

if (
    goal_mode == "Focus on one specific idea"
    and focus_node_id in node_by_id
    and focus_node_id not in plan.ordered_ids
    and marginals.get(focus_node_id, 0.5) < MASTERY_THRESHOLD
):
    focus_title = node_by_id[focus_node_id].title
    warn_col, btn_col = st.columns([3.6, 1.2], vertical_alignment="center")
    with warn_col:
        st.warning(
            f"Reaching **{focus_title}** takes **{focus_chain_min} min** across its prerequisites, "
            f"so your {budget_minutes}-min slider currently stops partway through."
        )
    with btn_col:
        if st.button(f"Set to {focus_chain_min} min", type="primary", use_container_width=True):
            st.session_state.budget_minutes = max(4, min(slider_max, focus_chain_min))
            st.rerun()

# Interactive Concept Map
map_height = recommended_iframe_height(ext)
dag_html = render_concept_dag_html(
    ext,
    marginals,
    plan.ordered_ids,
    height_px=map_height,
    source_type=st.session_state.source_type,
    focus_node_id=focus_node_id,
    source_url=st.session_state.source_url,
    calibrated=calibrated,
)
components.html(dag_html, height=map_height + 14, scrolling=True)

# ---------------------------------------------------------------------------
# Pure Two-Tab Learning Workspace Below the Map
# ---------------------------------------------------------------------------
tab_path, tab_calibrate = st.tabs(["Study Plan", "Personalize Map (Skip Basics)"])

with tab_path:
    completed_list = [nid for nid in st.session_state.session_completed if nid in node_by_id]
    total_session_items = len(plan.ordered_ids) + len(completed_list)

    top_plan_l, top_plan_r = st.columns([3.4, 1.2], vertical_alignment="center")
    with top_plan_l:
        if total_session_items > 0:
            st.progress(len(completed_list) / total_session_items)
            jump_note = (
                f" · Avoids **{plan.greedy_no_prereq_violations}** confusing jumps ahead of basics."
                if plan.greedy_no_prereq_violations > 0
                else ""
            )
            st.caption(
                f"Session progress: **{len(completed_list)} of {total_session_items}** concepts completed · "
                f"**{plan.total_minutes} min** left in your plan{jump_note}"
            )
    with top_plan_r:
        notes_md = build_study_notes_markdown(ext, plan.ordered_ids, goal_mode, plan.total_minutes)
        st.download_button(
            "Download Notes (.md)",
            data=notes_md,
            file_name="conceptgps_study_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if completed_list:
        with st.container(border=True):
            st.markdown("**Completed in this session**")
            for cid in completed_list:
                c_node = node_by_id[cid]
                cc1, cc2 = st.columns([4.0, 1.0], vertical_alignment="center")
                with cc1:
                    st.markdown(f"✓ **{c_node.title}** ({c_node.read_minutes} min)")
                with cc2:
                    if st.button("Undo", key=f"undo_{cid}", use_container_width=True):
                        prev = st.session_state.rating_backup.get(cid, "Shaky")
                        st.session_state.self_ratings[cid] = prev
                        st.session_state.session_completed = [x for x in st.session_state.session_completed if x != cid]
                        _sync_pill_widgets(ext)
                        st.rerun()

    if not plan.ordered_ids:
        st.success(
            "You already know every idea needed for this goal, or your time limit is shorter than the quickest step."
        )
    else:
        trail_chips = " &rarr; ".join(
            f'<span class="cg-trail-chip">{i}. {html.escape(node_by_id[nid].title)} ({node_by_id[nid].read_minutes}m)</span>'
            for i, nid in enumerate(plan.ordered_ids, start=1)
        )
        st.markdown(f'<div class="cg-trail-strip"><b>Path order:</b> {trail_chips}</div>', unsafe_allow_html=True)

        for step_num, nid in enumerate(plan.ordered_ids, start=1):
            node = node_by_id[nid]
            p = marginals[nid]
            pct = int(round(p * 100))
            status_txt = f"{node.read_minutes} min · {pct}% known" if calibrated else f"{node.read_minutes} min"
            goal_tag = (
                '<span class="cg-meta-pill" style="background:#fef3c7;color:#92400e;border:1px solid #f59e0b;">Target Goal</span>'
                if focus_node_id == nid
                else ""
            )
            with st.container(border=True):
                st.markdown(
                    f'<div class="cg-step-head">'
                    f'  <span class="cg-step-badge">Step {step_num}</span>'
                    f'  <span class="cg-step-title">{html.escape(node.title)}</span>'
                    f'  {goal_tag}'
                    f'  <span class="cg-step-meta">{html.escape(status_txt)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.write(node.summary)
                st.markdown(
                    f'<div class="cg-practice-box"><b>In practice:</b> {html.escape(node.example)}</div>',
                    unsafe_allow_html=True,
                )

                q_col, act_col = st.columns([3.6, 1.3], vertical_alignment="center")
                with q_col:
                    if st.session_state.source_type == "youtube":
                        secs = timestamp_to_seconds(node.source_location)
                        if secs is not None and st.session_state.source_url:
                            sep = "&" if "?" in st.session_state.source_url else "?"
                            st.markdown(
                                f"[▶ Jump to {node.source_location} in the YouTube video]({st.session_state.source_url}{sep}t={secs}s)"
                            )
                        badge_txt = (
                            f"Spoken around {node.source_location}"
                            if node.quote_verified
                            else f"Check video around {node.source_location}"
                        )
                    else:
                        badge_txt = (
                            f"From {node.source_location}"
                            if node.quote_verified
                            else f"Check {node.source_location} ({int(node.quote_match_score * 100)}% match)"
                        )
                    st.markdown(
                        f'<div class="cg-quote-line"><b>{html.escape(badge_txt)}:</b> &ldquo;{html.escape(node.source_quote)}&rdquo;</div>',
                        unsafe_allow_html=True,
                    )
                with act_col:
                    if st.button("✓ Got it — mark known", key=f"done_{nid}", use_container_width=True):
                        st.session_state.rating_backup[nid] = st.session_state.self_ratings.get(nid, "Shaky")
                        st.session_state.self_ratings[nid] = "Know it"
                        if nid not in st.session_state.session_completed:
                            st.session_state.session_completed.append(nid)
                        _sync_pill_widgets(ext)
                        st.rerun()

    path_set = set(plan.ordered_ids)
    already_known = [
        node_by_id[nid]
        for nid in topo_order
        if nid not in path_set and marginals.get(nid, 0.5) >= MASTERY_THRESHOLD
    ]
    saved_later = [
        node_by_id[nid]
        for nid in topo_order
        if nid not in path_set and marginals.get(nid, 0.5) < MASTERY_THRESHOLD
    ]
    if already_known or saved_later:
        with st.expander(
            f"Also on this map ({len(already_known)} known, {len(saved_later)} saved for later)",
            expanded=False,
        ):
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Already known (skipped)**")
                if not already_known:
                    st.caption("None marked known yet.")
                for kn in already_known:
                    st.markdown(f"- **{kn.title}**")
            with c_right:
                st.markdown("**Saved for later**")
                if not saved_later:
                    st.caption("All remaining topics fit inside your plan.")
                for ln in saved_later:
                    st.markdown(f"- **{ln.title}** ({ln.read_minutes} min)")

with tab_calibrate:
    intro_l, intro_r = st.columns([3.4, 1.3], vertical_alignment="center")
    with intro_l:
        st.caption(
            "Already familiar with parts of this material? Pass a quick skip-ahead question or tap known topics "
            "below to trim your path—or start fresh and follow the plan from Step 1."
        )
    with intro_r:
        if st.button("Start from scratch", use_container_width=True):
            st.session_state.self_ratings = {n.id: "Shaky" for n in ext.nodes}
            st.session_state.quiz_answers = {}
            st.session_state.last_feedback = None
            st.session_state.gaps_caught = 0
            st.session_state.session_completed = []
            st.session_state.rating_backup = {}
            _sync_pill_widgets(ext)
            st.rerun()

    col_quiz, col_rate = st.columns([1.15, 1.0])

    with col_quiz:
        with st.container(border=True):
            st.markdown("#### Optional Skip-Ahead Check")
            if st.session_state.last_feedback:
                was_right, prev_expl = st.session_state.last_feedback
                if was_right:
                    st.success(f"Correct! {prev_expl}")
                else:
                    st.info(f"Good catch to review — {prev_expl}")

            recs = rank_diagnostic_questions(ext, st.session_state.self_ratings, st.session_state.quiz_answers, weights)
            if not recs:
                st.success("All skip-ahead checks completed! Look at your updated map above.")
            else:
                top = recs[0]
                q = top.question
                if top.downstream_reach > 0:
                    noun = "concept" if top.downstream_reach == 1 else "concepts"
                    why_msg = (
                        f"Skip-ahead benefit: Knowing this clarifies **{top.downstream_reach}** connected {noun} on your map."
                    )
                else:
                    why_msg = "Answering this updates readiness across connected topics on your map."
                st.info(why_msg)
                st.markdown(f"**{q.question}**")
                choice = st.radio("Choose one answer:", q.options, index=None, key=f"choice_{q.id}")
                if st.button("Check Answer", type="primary", disabled=(choice is None), use_container_width=True):
                    is_right = q.options.index(choice) == q.correct_index
                    if not is_right and st.session_state.self_ratings.get(q.concept_id) == "Know it":
                        st.session_state.gaps_caught += 1
                    st.session_state.quiz_answers[q.id] = is_right
                    st.session_state.last_feedback = (is_right, q.explanation)
                    st.rerun()

            if st.session_state.quiz_answers:
                answered_n = len(st.session_state.quiz_answers)
                correct_n = sum(1 for v in st.session_state.quiz_answers.values() if v)
                st.caption(f"Answered: {answered_n} · Correct: {correct_n}/{answered_n}")
                if st.button("Reset Quiz Answers"):
                    st.session_state.quiz_answers = {}
                    st.session_state.last_feedback = None
                    st.session_state.gaps_caught = 0
                    st.rerun()

    with col_rate:
        with st.container(border=True):
            st.markdown("#### Tap Ideas You Already Know")
            st.caption("Tap any topic you already understand cleanly to skip it and unlock advanced ideas faster.")
            doc_seq = int(st.session_state.get("doc_seq", 0))
            ordered_titles = [node_by_id[nid].title for nid in topo_order if nid in node_by_id]
            id_by_title = {node_by_id[nid].title: nid for nid in topo_order if nid in node_by_id}

            k_key = f"known_pills_{doc_seq}"
            n_key = f"new_pills_{doc_seq}"
            if k_key not in st.session_state:
                st.session_state[k_key] = [
                    node_by_id[nid].title for nid in topo_order if st.session_state.self_ratings.get(nid) == "Know it"
                ]
            if n_key not in st.session_state:
                st.session_state[n_key] = [
                    node_by_id[nid].title for nid in topo_order if st.session_state.self_ratings.get(nid) == "New to me"
                ]

            if hasattr(st, "pills"):
                selected_known = st.pills(
                    "Already know (click to toggle)",
                    ordered_titles,
                    selection_mode="multi",
                    key=k_key,
                )
            else:
                selected_known = st.multiselect(
                    "Already know",
                    ordered_titles,
                    key=k_key,
                )

            with st.expander("Mark specific topics as brand new to you (optional)", expanded=False):
                unfamiliar_choices = [t for t in ordered_titles if t not in set(selected_known or [])]
                if hasattr(st, "pills"):
                    selected_new = st.pills(
                        "Completely new to me",
                        unfamiliar_choices,
                        selection_mode="multi",
                        key=n_key,
                    )
                else:
                    selected_new = st.multiselect(
                        "Completely new to me",
                        unfamiliar_choices,
                        key=n_key,
                    )

            known_set = {id_by_title[t] for t in (selected_known or []) if t in id_by_title}
            new_set = {id_by_title[t] for t in (selected_new or []) if t in id_by_title} - known_set
            desired_ratings = {
                n.id: ("Know it" if n.id in known_set else ("New to me" if n.id in new_set else "Shaky"))
                for n in ext.nodes
            }
            if desired_ratings != st.session_state.self_ratings:
                st.session_state.self_ratings = desired_ratings
                st.rerun()

# ---------------------------------------------------------------------------
# Quiet Footer Drawer for Study Feedback (Does Not Compete with Core Flow)
# ---------------------------------------------------------------------------
st.divider()
with st.expander("Participating in our Stanford CS221 user study? Share 1-min feedback (no login needed)", expanded=False):
    st.caption(
        "Submitting below saves anonymized session metrics and comments directly to the researcher—"
        "no uploaded document text or personal details are stored."
    )
    elapsed_sec = int(time.time() - (st.session_state.session_start or time.time()))
    mastered_count = sum(1 for p in marginals.values() if p >= MASTERY_THRESHOLD)

    with st.form("study_feedback_form"):
        consent_ok = st.checkbox(
            "Voluntary consent: I agree to share my anonymized interaction metrics and feedback for a Stanford CS221 class project. I can stop anytime.",
            value=False,
        )
        c1, c2 = st.columns(2)
        with c1:
            participant_id = st.text_input(
                "Anonymous nickname or initials (e.g. Friend-A)",
                placeholder="Friend-A",
            )
            t_col1, t_col2 = st.columns([1.3, 1])
            with t_col1:
                baseline_usual_val = st.number_input(
                    "How long would this PDF, article, or video usually take you?",
                    min_value=0.5,
                    max_value=500.0,
                    value=15.0,
                    step=0.5,
                )
            with t_col2:
                baseline_unit = st.selectbox("Unit", ["Minutes", "Hours"], index=0)
            baseline_usual_min = int(round(baseline_usual_val * (60.0 if baseline_unit == "Hours" else 1.0)))
            found_prereq_gap = st.radio(
                "Did the map or check highlight a foundational idea you might have skipped?",
                ["Yes", "No", "Not sure"],
                horizontal=True,
            )
        with c2:
            helpfulness = st.slider("How useful was the step-by-step plan? (1 = low, 5 = very useful)", 1, 5, 4)
            clarity = st.slider("How easy was the visual map to follow? (1 = confusing, 5 = very clear)", 1, 5, 4)
            would_use_again = st.radio(
                "Would you use ConceptGPS on a real book, article, or YouTube video?",
                ["Yes", "Maybe", "No"],
                horizontal=True,
            )

        what_worked = st.text_area(
            "What worked best or felt genuinely helpful?",
            placeholder="e.g., Clicking boxes or arrows to see exact quotes and why concepts connect...",
            height=75,
        )
        what_improve = st.text_area(
            "What felt confusing, slow, or worth improving?",
            placeholder="e.g., Anything unclear in the map or study plan...",
            height=75,
        )
        submitted = st.form_submit_button("Submit Feedback", type="primary", use_container_width=True)

    if submitted:
        if not consent_ok:
            st.error("Please check the voluntary consent box above before submitting.")
        else:
            nick = participant_id.strip() or "Anonymous"
            row = {
                "participant_id": nick,
                "consent_given": True,
                "doc_title": ext.doc_title,
                "source_type": st.session_state.source_type,
                "goal_mode": goal_mode,
                "budget_minutes": budget_minutes,
                "n_concepts": len(ext.nodes),
                "n_prereq_edges": len(ext.edges),
                "quotes_verified": verified_count,
                "quiz_answered": len(st.session_state.quiz_answers),
                "quiz_correct": sum(1 for v in st.session_state.quiz_answers.values() if v),
                "overconfident_gaps_caught": st.session_state.gaps_caught,
                "mastered_after_calibration": mastered_count,
                "path_steps": len(plan.ordered_ids),
                "path_minutes": plan.total_minutes,
                "path_expected_gain": plan.expected_gain,
                "linear_baseline_gain": plan.linear_baseline_gain,
                "greedy_prereq_violations": plan.greedy_no_prereq_violations,
                "elapsed_seconds": elapsed_sec,
                "baseline_usual_minutes": int(baseline_usual_min),
                "found_prereq_gap": found_prereq_gap,
                "helpfulness_rating": int(helpfulness),
                "clarity_rating": int(clarity),
                "would_use_again": would_use_again,
                "what_worked_well": what_worked.strip(),
                "what_to_improve": what_improve.strip(),
            }
            try:
                secrets_obj = st.secrets
            except Exception:
                secrets_obj = None
            row_id, sinks = save_response(row, st_secrets=secrets_obj)
            st.session_state.submitted_id = row_id
            st.success(f"Thank you, {nick}! Your feedback has been saved privately for the researcher.")
