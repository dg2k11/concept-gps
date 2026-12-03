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
    RATING_LIKELIHOOD,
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
from viz import recommended_iframe_height, render_concept_dag_html

st.set_page_config(page_title="ConceptGPS", page_icon="🧭", layout="wide")


def _inject_styles() -> None:
    """Applies clean editorial styling on top of Streamlit's light theme."""
    st.markdown(
        """
        <style>
          header[data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(6px);
            height: 2.3rem;
          }
          section[data-testid="stSidebar"] {
            background-color: #f8fafc;
            border-right: 1px solid #e2e8f0;
          }
          .block-container {
            padding-top: 2.2rem;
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
            margin-top: 6px;
            margin-bottom: 8px;
          }
          div[data-baseweb="tab-highlight"] {
            display: none;
          }
          button[data-baseweb="tab"] {
            height: 38px;
            padding: 0 18px;
            border-radius: 9999px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            color: #475569;
            font-weight: 600;
            font-size: 14px;
            transition: all 0.15s ease;
          }
          button[data-baseweb="tab"]:hover {
            background: #f1f5f9;
            color: #0f172a;
          }
          button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #eff6ff;
            border-color: #93c5fd;
            color: #1d4ed8;
          }
          .cg-hero {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 18px 22px 16px 22px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
          }
          .cg-eyebrow-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
            margin-bottom: 8px;
          }
          .cg-brand-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: #0f172a;
            color: #ffffff;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.01em;
            padding: 3px 10px;
            border-radius: 999px;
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
          .cg-source-link {
            margin-left: auto;
            font-size: 12.5px;
            font-weight: 600;
            color: #1d4ed8;
            text-decoration: none;
          }
          .cg-source-link:hover {
            text-decoration: underline;
          }
          .cg-doc-title {
            font-size: 1.55rem;
            font-weight: 750;
            letter-spacing: -0.025em;
            line-height: 1.25;
            color: #0f172a;
            margin: 0 0 4px 0;
          }
          .cg-doc-thesis {
            font-size: 0.94rem;
            line-height: 1.5;
            color: #475569;
            margin: 0 0 14px 0;
          }
          .cg-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            padding-top: 12px;
            border-top: 1px solid #f1f5f9;
          }
          @media (max-width: 780px) {
            .cg-kpi-grid {
              grid-template-columns: repeat(2, minmax(0, 1fr));
            }
          }
          .cg-kpi-item {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 9px 12px;
          }
          .cg-kpi-label {
            font-size: 11.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 2px;
          }
          .cg-kpi-val {
            font-size: 1.35rem;
            font-weight: 750;
            color: #0f172a;
            line-height: 1.2;
          }
          .cg-kpi-sub {
            font-size: 12px;
            color: #475569;
            margin-top: 2px;
          }
          .cg-delta-pos {
            color: #15803d;
            font-weight: 600;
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
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_dynamic_widget_keys() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith(("rate_", "choice_", "focus_target_")):
            del st.session_state[key]


def _set_self_rating(nid: str, rating: str) -> None:
    st.session_state.self_ratings[nid] = rating
    st.session_state[f"rate_{nid}"] = rating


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
    for n in extraction.nodes:
        st.session_state[f"rate_{n.id}"] = "Shaky"
    st.session_state.quiz_answers = {}
    st.session_state.last_feedback = None
    st.session_state.session_start = time.time()
    st.session_state.gaps_caught = 0
    st.session_state.submitted_id = None
    st.session_state.last_goal_signature = None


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
    # Prefer a rich high-importance milestone node with real prerequisites (not a trivial root)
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
    # Get the big picture fast: ~50% of unread material (high-leverage core path)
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

# Ensure initial sample graph is loaded before sidebar goal controls read it
if st.session_state.extraction is None:
    demo_ext, demo_text = load_demo_graph()
    _reset_map(demo_ext, demo_text, cycles_broken=0, source_type="demo")

ext = st.session_state.extraction
marginals_pre = compute_exact_marginals(ext, st.session_state.self_ratings, st.session_state.quiz_answers)
dag_graph = build_nx_dag(ext)
topo_order = list(nx.topological_sort(dag_graph))
node_by_id = {n.id: n for n in ext.nodes}

# ---------------------------------------------------------------------------
# Sidebar: Clean Source Loader + Smart Goal & Time Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧭 ConceptGPS")
    st.caption("Turn any PDF, article, or YouTube talk into a clear visual map and study path.")

    api_key = _resolve_api_key()
    model_name = DEFAULT_GEMINI_MODEL

    st.markdown("##### 1. Load Content")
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
            label_visibility="collapsed",
        )

    if input_mode == "PDF":
        uploaded = st.file_uploader("Upload PDF (up to 400 pages / 50 MB)", type=["pdf"])
        if st.button("Build My Map", type="primary", use_container_width=True, key="btn_pdf"):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
            elif not uploaded:
                st.error("Upload a PDF file first.")
            else:
                with st.spinner("Reading PDF and mapping key ideas (~6-15s)..."):
                    try:
                        doc = ingest_pdf_bytes(uploaded.read(), uploaded.name)
                        new_ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                        _reset_map(new_ext, doc.full_text, cycles, source_type="pdf")
                        if doc.truncated:
                            st.info("Very long PDF was trimmed to the first 120,000 words (~400 pages).")
                        st.rerun()
                    except Exception as exc:
                        st.error(_friendly_error(exc))

    elif input_mode == "Link / Video":
        url = st.text_input(
            "Web article or YouTube link",
            placeholder="https://www.youtube.com/watch?v=... or article URL",
        )
        st.caption("Supports public web pages, essays, and public YouTube videos.")
        if st.button("Build My Map", type="primary", use_container_width=True, key="btn_url"):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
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
        pasted = st.text_area("Paste text or transcript", height=140)
        if st.button("Build My Map", type="primary", use_container_width=True, key="btn_text"):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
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
        if st.button("Reset to Sample Reading", use_container_width=True):
            demo_ext, demo_text = load_demo_graph()
            _reset_map(demo_ext, demo_text, cycles_broken=0, source_type="demo")
            st.rerun()
    else:
        st.caption("Showing the built-in sample reading. Upload any PDF or link above.")

    st.divider()
    st.markdown("##### 2. Your Goal & Time")
    goal_mode = st.selectbox(
        "How do you want to learn this?",
        ["Get the big picture fast", "Learn it thoroughly", "Focus on one specific idea"],
        key="goal_mode_select",
    )

    focus_node_id = None
    focus_chain_min = 0
    focus_chain_ids: list[str] = []
    if goal_mode == "Focus on one specific idea":
        ordered_titles = [node_by_id[nid].title for nid in topo_order if nid in node_by_id]
        id_by_title = {node_by_id[nid].title: nid for nid in topo_order if nid in node_by_id}
        default_focus_id = _default_focus_node_id(ext)
        focus_key = f"focus_target_{st.session_state.doc_seq}"
        if focus_key not in st.session_state and default_focus_id in node_by_id:
            st.session_state[focus_key] = node_by_id[default_focus_id].title
        chosen_title = st.selectbox(
            "Which idea do you want to understand?",
            ordered_titles,
            key=focus_key,
        )
        focus_node_id = id_by_title[chosen_title]
        focus_chain_min, focus_chain_ids = _focus_chain_minutes(ext, marginals_pre, focus_node_id)

    total_doc_minutes = max(10, sum(n.read_minutes for n in ext.nodes))
    slider_max = max(60, total_doc_minutes + 5)

    # Whenever the user switches Goal (or switches Target idea, or loads a new document),
    # adapt the time slider automatically so the Concept Map visibly reflects that goal.
    goal_sig = (st.session_state.doc_seq, goal_mode, focus_node_id)
    if st.session_state.last_goal_signature != goal_sig:
        rec_budget = _recommended_budget_for_goal(ext, marginals_pre, goal_mode, focus_node_id)
        st.session_state.budget_minutes = max(4, min(slider_max, rec_budget))
        st.session_state.last_goal_signature = goal_sig

    st.session_state.budget_minutes = max(4, min(slider_max, int(st.session_state.budget_minutes)))
    budget_minutes = st.slider(
        "Time you have (minutes)",
        min_value=4,
        max_value=slider_max,
        step=1,
        key="budget_minutes",
    )

    if goal_mode == "Get the big picture fast":
        st.caption("Highlights high-impact thesis ideas cleanly within a quick session.")
    elif goal_mode == "Learn it thoroughly":
        st.caption("Expands your map to cover every concept cleanly from foundations up.")
    elif focus_node_id:
        focus_title = node_by_id[focus_node_id].title
        st.caption(
            f"Isolates only the {len(focus_chain_ids)} step(s) (~{focus_chain_min} min) needed to grasp {focus_title}."
        )

    st.divider()
    st.caption(
        "Privacy: Uploaded files and links stay in memory for your session only and are never saved."
    )

# ---------------------------------------------------------------------------
# Compute Personalized Plan & Hero Header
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

source_link_html = ""
if st.session_state.source_url:
    lbl = "Open video ↗" if st.session_state.source_type == "youtube" else "Open source ↗"
    source_link_html = (
        f'<a class="cg-source-link" href="{html.escape(st.session_state.source_url)}" '
        f'target="_blank" rel="noopener">{lbl}</a>'
    )

verified_count = sum(1 for n in ext.nodes if n.quote_verified)
cov_delta = plan.coverage_pct - plan.linear_coverage_pct
grounding_note = "timestamps verified" if st.session_state.source_type == "youtube" else "quotes verified"

if cov_delta > 0:
    cov_sub = f'<span class="cg-delta-pos">+{cov_delta}% vs reading linearly</span>'
elif plan.coverage_pct == 100:
    cov_sub = '<span class="cg-delta-pos">Full goal covered</span>'
else:
    cov_sub = "Zero skipped basics"

hero_html = (
    f'<div class="cg-hero">'
    f'  <div class="cg-eyebrow-row">'
    f'    <span class="cg-brand-pill">🧭 ConceptGPS</span>'
    f'    <span class="cg-meta-pill">{html.escape(src_label)}</span>'
    f'    <span class="cg-goal-pill">{html.escape(goal_chip)}</span>'
    f'    {source_link_html}'
    f'  </div>'
    f'  <div class="cg-doc-title">{html.escape(ext.doc_title)}</div>'
    f'  <div class="cg-doc-thesis">{html.escape(ext.doc_thesis)}</div>'
    f'  <div class="cg-kpi-grid">'
    f'    <div class="cg-kpi-item" title="Main ideas mapped from basics on the left to takeaways on the right">'
    f'      <div class="cg-kpi-label">Key Ideas</div>'
    f'      <div class="cg-kpi-val">{len(ext.nodes)} ideas</div>'
    f'      <div class="cg-kpi-sub">{len(ext.edges)} connections</div>'
    f'    </div>'
    f'    <div class="cg-kpi-item" title="Every concept is checked against an exact quote or video timestamp">'
    f'      <div class="cg-kpi-label">Source Check</div>'
    f'      <div class="cg-kpi-val">{verified_count} of {len(ext.nodes)}</div>'
    f'      <div class="cg-kpi-sub">{html.escape(grounding_note)}</div>'
    f'    </div>'
    f'    <div class="cg-kpi-item" title="Recommended steps fitting cleanly inside your time budget">'
    f'      <div class="cg-kpi-label">Your Study Plan</div>'
    f'      <div class="cg-kpi-val">{len(plan.ordered_ids)} steps</div>'
    f'      <div class="cg-kpi-sub">{plan.total_minutes} of {budget_minutes} min budget</div>'
    f'    </div>'
    f'    <div class="cg-kpi-item" title="Share of your unread goal ideas covered without skipping prerequisites">'
    f'      <div class="cg-kpi-label">Goal Coverage</div>'
    f'      <div class="cg-kpi-val">{plan.coverage_pct}%</div>'
    f'      <div class="cg-kpi-sub">{cov_sub}</div>'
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
    warn_col, btn_col = st.columns([3.5, 1.2])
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
)
components.html(dag_html, height=map_height + 14, scrolling=True)

# ---------------------------------------------------------------------------
# Actionable Workspace Tabs Below the Map
# ---------------------------------------------------------------------------
tab_path, tab_calibrate, tab_study = st.tabs(
    ["Study Plan", "Personalize Map", "Share Feedback"]
)

with tab_path:
    if not plan.ordered_ids:
        st.success(
            "You already know every idea needed for this goal, or your time slider is shorter than the quickest step."
        )
    else:
        jump_note = ""
        if plan.greedy_no_prereq_violations > 0:
            jump_note = (
                f" Following this order avoids **{plan.greedy_no_prereq_violations}** confusing jumps ahead of basics."
            )
        st.markdown(
            f"**{len(plan.ordered_ids)}-step plan · {plan.total_minutes} of {budget_minutes} min** — "
            f"Ordered from foundations to takeaways.{jump_note}"
        )

        for step_num, nid in enumerate(plan.ordered_ids, start=1):
            node = node_by_id[nid]
            p = marginals[nid]
            pct = int(round(p * 100))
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
                    f'  <span class="cg-step-meta">{node.read_minutes} min &bull; {pct}% familiar</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.write(node.summary)
                st.markdown(
                    f'<div class="cg-practice-box"><b>In practice:</b> {html.escape(node.example)}</div>',
                    unsafe_allow_html=True,
                )

                q_col, act_col = st.columns([3.6, 1.2])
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
                    if st.button("✓ Mark as known", key=f"done_{nid}", use_container_width=True):
                        _set_self_rating(nid, "Know it")
                        st.rerun()

    # Show calm overview of anything skipped or saved for later so nothing feels hidden
    path_set = set(plan.ordered_ids)
    already_known = [node_by_id[nid] for nid in topo_order if nid not in path_set and marginals.get(nid, 0.5) >= MASTERY_THRESHOLD]
    saved_later = [node_by_id[nid] for nid in topo_order if nid not in path_set and marginals.get(nid, 0.5) < MASTERY_THRESHOLD]
    if already_known or saved_later:
        with st.expander(
            f"Other topics on this map ({len(already_known)} known, {len(saved_later)} saved for later)",
            expanded=False,
        ):
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Already known (skipped)**")
                if not already_known:
                    st.caption("None marked known yet.")
                for kn in already_known:
                    st.markdown(f"- **{kn.title}** ({int(round(marginals[kn.id] * 100))}% familiar)")
            with c_right:
                st.markdown("**Saved for later**")
                if not saved_later:
                    st.caption("All remaining topics fit inside your plan.")
                for ln in saved_later:
                    st.markdown(f"- **{ln.title}** ({ln.read_minutes} min)")

with tab_calibrate:
    col_quiz, col_rate = st.columns([1.2, 1.0])

    with col_quiz:
        with st.container(border=True):
            st.markdown("#### Quick Knowledge Check")
            if st.session_state.last_feedback:
                was_right, prev_expl = st.session_state.last_feedback
                if was_right:
                    st.success(f"Correct! {prev_expl}")
                else:
                    st.error(f"Good catch — worth reviewing. {prev_expl}")

            recs = rank_diagnostic_questions(ext, st.session_state.self_ratings, st.session_state.quiz_answers, weights)
            if not recs:
                st.success("All check-in questions answered! Check your updated map and plan.")
            else:
                top = recs[0]
                q = top.question
                if top.downstream_reach > 0:
                    noun = "concept" if top.downstream_reach == 1 else "concepts"
                    why_msg = (
                        f"Checking this idea also helps calibrate **{top.downstream_reach}** connected {noun} on your map."
                    )
                else:
                    why_msg = "Answering this sharpens the remaining confidence bars on your map."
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
                st.caption(
                    f"Answered: {answered_n} · Correct: {correct_n}/{answered_n} · "
                    f"Hidden gaps spotted: {st.session_state.gaps_caught}"
                )
                if st.button("Reset Quiz Answers"):
                    st.session_state.quiz_answers = {}
                    st.session_state.last_feedback = None
                    st.session_state.gaps_caught = 0
                    st.rerun()

    with col_rate:
        with st.container(border=True):
            hdr_c, rst_c = st.columns([2.4, 1.0])
            with hdr_c:
                st.markdown("#### Tap What You Know")
            with rst_c:
                if st.button("Reset", use_container_width=True):
                    for n in ext.nodes:
                        _set_self_rating(n.id, "Shaky")
                    st.rerun()
            st.caption("Connected topics on your map update automatically.")
            rating_options = list(RATING_LIKELIHOOD.keys())
            changed = False
            for nid in topo_order:
                if nid not in node_by_id:
                    continue
                node = node_by_id[nid]
                cur = st.session_state.self_ratings.get(node.id, "Shaky")
                w_key = f"rate_{node.id}"
                if hasattr(st, "segmented_control"):
                    if st.session_state.get(w_key) not in rating_options:
                        st.session_state[w_key] = cur
                    new_val = st.segmented_control(
                        f"{node.title} ({node.read_minutes} min)",
                        rating_options,
                        key=w_key,
                    )
                    if not new_val:
                        new_val = cur
                        st.session_state[w_key] = cur
                else:
                    new_val = st.select_slider(
                        f"{node.title} ({node.read_minutes} min)",
                        options=rating_options,
                        value=cur,
                        key=w_key,
                    )
                if new_val != cur:
                    st.session_state.self_ratings[node.id] = new_val
                    changed = True
            if changed:
                st.rerun()

with tab_study:
    st.markdown("#### Quick Study Feedback (No Login Required)")
    st.write(
        "Thank you for trying ConceptGPS! Submitting below saves your anonymized session metrics "
        "and feedback for a Stanford CS221 class study—no uploaded document text or personal details are saved."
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
            baseline_usual_min = int(
                round(baseline_usual_val * (60.0 if baseline_unit == "Hours" else 1.0))
            )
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
            placeholder="e.g., Clicking boxes to see exact quotes, or knowing which video timestamp to jump to...",
            height=80,
        )
        what_improve = st.text_area(
            "What felt confusing, slow, or worth improving?",
            placeholder="e.g., Too many sliders, or wanted a shorter plan...",
            height=80,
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
