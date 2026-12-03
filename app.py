"""ConceptGPS: turn a PDF, web article, or YouTube video into a prerequisite map and a study route."""

from __future__ import annotations

import hashlib
import hmac
import html
import os
import time

import networkx as nx
import requests
import streamlit as st
import streamlit.components.v1 as components
from pydantic import ValidationError

from cs221_engine import (
    MASTERY_THRESHOLD,
    ReadingPlan,
    build_nx_dag,
    compute_exact_marginals,
    default_focus_node,
    focus_chain,
    goal_weights,
    plan_reading_path,
    rank_diagnostic_questions,
    suggested_minutes,
)
from graph_builder import (
    DEFAULT_GEMINI_MODEL,
    extract_concept_graph,
    extract_concept_graph_from_youtube,
    load_demo_graph,
)
from ingest import (
    ingest_pasted_text,
    ingest_pdf_bytes,
    ingest_url,
    pick_source,
    timestamp_to_seconds,
)
from study_store import LAST_BACKUP, backup_status, load_all_responses, responses_to_csv, save_response
from ui_theme import (
    APP_CSS,
    doc_header_html,
    done_row_html,
    finish_html,
    how_it_works_html,
    landing_hero_html,
    landing_preview_html,
    route_summary_html,
    section_html,
    step_header_html,
    topbar_html,
)
from viz import join_titles, recommended_iframe_height, render_concept_dag_html
from notes_export import build_notes_docx, build_notes_pdf, gather_notes, notes_filename

st.set_page_config(
    page_title="ConceptGPS · Learn any document in the right order",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(APP_CSS, unsafe_allow_html=True)

GOAL_KEYS = ["big", "all", "focus"]
GOAL_LABELS = {
    "big": ":material/bolt: Big picture",
    "all": ":material/menu_book: Learn it all",
    "focus": ":material/my_location: One idea",
}
GOAL_ENGINE = {
    "big": "Get the big picture fast",
    "all": "Learn it thoroughly",
    "focus": "Focus on one specific idea",
}
GOAL_NAMES = {"big": "Big picture", "all": "Learn it all", "focus": "One idea"}
SOURCE_LABELS = {
    "demo": "Sample reading",
    "pdf": "PDF",
    "url": "Web article",
    "youtube": "YouTube video",
    "text": "Pasted text",
}

ss = st.session_state


# ---------------------------------------------------------------------------
# Session state and callbacks
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "view": "landing",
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
        "goal_key": "big",
        "last_goal_signature": None,
        "done_ids": [],
        "added_back_ids": [],
        "uploader_nonce": 0,
        "pending_build": None,
        "build_cache": {},
        "just_built": "",
    }
    for key, val in defaults.items():
        if key not in ss:
            ss[key] = val


SOURCE_WIDGET_PREFIXES = ("src_pdf_", "src_link_", "src_title_", "src_text_")


def _known_key() -> str:
    return f"known_pills_{ss.doc_seq}"


def _load_document(extraction, source_text: str, cycles: int, source_type: str, source_url: str = "") -> None:
    for key in list(ss.keys()):
        if key.startswith(("choice_", "focus_target_", "known_pills_")):
            del ss[key]
    ss.pending_build = None
    ss.extraction = extraction
    ss.doc_seq = int(ss.doc_seq) + 1
    ss.source_text = source_text
    ss.source_type = source_type
    ss.source_url = source_url
    ss.cycles_broken = cycles
    ss.self_ratings = {n.id: "Shaky" for n in extraction.nodes}
    ss.quiz_answers = {}
    ss.last_feedback = None
    ss.session_start = time.time()
    ss.gaps_caught = 0
    ss.submitted_id = None
    ss.last_goal_signature = None
    ss.done_ids = []
    ss.added_back_ids = []
    ss[_known_key()] = []
    ss.view = "workspace"
    ss.just_built = f"Your map is ready: {len(extraction.nodes)} key ideas"


def _go_landing() -> None:
    ss.view = "landing"
    ss.pending_build = None
    for key in list(ss.keys()):
        if key.startswith(SOURCE_WIDGET_PREFIXES):
            del ss[key]
    ss.uploader_nonce = int(ss.uploader_nonce) + 1


def _go_workspace() -> None:
    if ss.extraction is not None:
        ss.pending_build = None
        ss.view = "workspace"


# Plan settings that live in widgets on the map page
WORKSPACE_WIDGET_KEYS = ("goal_key", "budget_minutes")
WORKSPACE_WIDGET_PREFIXES = ("known_pills_", "focus_target_", "choice_")


def _keep_plan_settings() -> None:
    """Keeps the plan settings (goal, time, ideas marked as known, focus idea, picked answers)
    through a trip to the landing page and back.

    Streamlit forgets a widget's value on any run that doesn't draw the widget, and a widget
    that comes back only shows a saved value if that value was set in the same run. Re-saving
    these keys at the top of both pages, before any widget is drawn, covers both cases.
    """
    for key in list(ss.keys()):
        if key in WORKSPACE_WIDGET_KEYS or key.startswith(WORKSPACE_WIDGET_PREFIXES):
            ss[key] = ss[key]


def _load_sample() -> None:
    ext, text = load_demo_graph()
    _load_document(ext, text, 0, "demo")


def _mark_done(nid: str) -> None:
    if nid not in ss.done_ids:
        ss.done_ids = ss.done_ids + [nid]


def _undo_done(nid: str) -> None:
    ss.done_ids = [x for x in ss.done_ids if x != nid]


def _mark_known(nid: str) -> None:
    key = _known_key()
    current = list(ss.get(key, []))
    if nid not in current:
        ss[key] = current + [nid]
    ss.added_back_ids = [x for x in ss.added_back_ids if x != nid]
    ss.done_ids = [x for x in ss.done_ids if x != nid]


def _add_back(nid: str) -> None:
    if nid not in ss.added_back_ids:
        ss.added_back_ids = ss.added_back_ids + [nid]
    key = _known_key()
    ss[key] = [x for x in ss.get(key, []) if x != nid]


def _clear_known() -> None:
    ss[_known_key()] = []
    ss.added_back_ids = []


def _set_budget(minutes: int) -> None:
    ss.budget_minutes = int(minutes)


def _keep_going() -> None:
    ss.goal_key = "all"


def _quiz_known_ids(ext) -> set[str]:
    """Ideas the reader answered right, with no missed question on the same idea."""
    right: set[str] = set()
    wrong: set[str] = set()
    for q in ext.questions:
        if q.id in ss.quiz_answers:
            (right if ss.quiz_answers[q.id] else wrong).add(q.concept_id)
    return right - wrong


def _check_answer(qid: str, choice_key: str) -> None:
    ext = ss.extraction
    question = next((q for q in ext.questions if q.id == qid), None)
    choice = ss.get(choice_key)
    if question is None or choice is None:
        return
    is_right = question.options.index(choice) == question.correct_index
    ss.quiz_answers = {**ss.quiz_answers, qid: is_right}
    title = next((n.title for n in ext.nodes if n.id == question.concept_id), "That idea")
    message = question.explanation
    key = _known_key()
    if not is_right and question.concept_id in ss.get(key, []):
        ss[key] = [x for x in ss[key] if x != question.concept_id]
        ss.gaps_caught = int(ss.gaps_caught) + 1
        message = f"{question.explanation} We put {title} back in your route so you can review it."
    elif is_right:
        # A right answer skips that one idea. It never marks the ideas built on it as known.
        if question.concept_id in ss.added_back_ids:
            message = f"{question.explanation} {title} stays in your route because you chose to keep it."
        elif question.concept_id in _quiz_known_ids(ext):
            message = f"{question.explanation} You know {title}, so your route skips it."
        else:
            message = f"{question.explanation} {title} stays in your route because you missed another question on it."
    else:
        message = f"{question.explanation} {title} stays in your route."
    ss.last_feedback = (is_right, message)


def _reset_quiz() -> None:
    ss.quiz_answers = {}
    ss.last_feedback = None
    ss.gaps_caught = 0


# ---------------------------------------------------------------------------
# Secrets and errors
# ---------------------------------------------------------------------------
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


def _friendly_error(exc: BaseException, is_youtube: bool = False) -> str:
    """Turns build failures into plain-language messages with a clear next step."""
    msg = str(exc)
    low = msg.lower()
    if "api_key_invalid" in low or "api key not valid" in low:
        return (
            "The server's Gemini API key was rejected (expired or invalid). "
            "App owner: update `GEMINI_API_KEY` in Streamlit Cloud → Settings → Secrets."
        )
    if isinstance(exc, requests.exceptions.HTTPError):
        code = exc.response.status_code if exc.response is not None else None
        if code in (401, 403):
            return "That site doesn't let apps read its pages. Save the page as a PDF and upload it, or paste the text instead."
        if code == 404:
            return "We couldn't find that page. Check the link and try again."
        return f"That site sent back an error ({code}). Try again, or paste the text instead."
    if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
        return "We couldn't reach that site. Check the link, or try again in a moment."
    if isinstance(exc, requests.exceptions.RequestException):
        return "We couldn't open that link. Check that it's a full web address starting with https://."
    if any(s in low for s in ("resource_exhausted", "quota", "overloaded", "unavailable", "503", "429", "deadline")):
        return "The AI service is busy right now. Please try again in a minute."
    if is_youtube:
        return (
            "We couldn't read that YouTube video. Check that it's public "
            "(not private, members-only, or age-restricted) and try again."
        )
    if isinstance(exc, ValidationError):
        return "The AI sent back an incomplete map. Please try again."
    if isinstance(exc, ValueError):
        return msg
    return f"Something went wrong while building your map. Please try again. ({msg[:160]})"


MISSING_KEY_MSG = (
    "This copy of ConceptGPS has no Gemini API key yet, so it can only show the sample. "
    'App owner: add `GEMINI_API_KEY = "..."` under Manage app → Settings → Secrets.'
)


# ---------------------------------------------------------------------------
# Building maps: one queued request, honest progress, safe if interrupted
# ---------------------------------------------------------------------------
BUILD_LABELS = {
    "pdf": "Building your map from {name}",
    "url": "Building your map from the link",
    "youtube": "Building your map from the YouTube video",
    "text": "Building your map from your text",
}


def _queue_build(kind: str, value: str, pdf_name: str = "", pdf_bytes: bytes = b"", title: str = "") -> None:
    ss.pending_build = {
        "kind": kind,
        "value": value,
        "pdf_name": pdf_name,
        "pdf_bytes": pdf_bytes,
        "title": title,
    }


def _request_key(req: dict) -> tuple[str, str]:
    if req["kind"] == "pdf":
        return "pdf", hashlib.sha256(req["pdf_bytes"]).hexdigest()
    if req["kind"] == "text":
        return "text", hashlib.sha256(req["value"].encode("utf-8")).hexdigest()
    return req["kind"], req["value"]


def _remember_result(key: tuple[str, str], result: dict) -> dict:
    """Keeps the last few results in this session so an interrupted build resumes instantly."""
    cache = dict(ss.build_cache)
    cache[key] = result
    while len(cache) > 3:
        cache.pop(next(iter(cache)))
    ss.build_cache = cache
    return result


def _extract_for_request(req: dict, api_key: str, status) -> dict:
    kind = req["kind"]
    key = _request_key(req)
    if kind == "pdf":
        status.write("Reading the PDF...")
        doc = ingest_pdf_bytes(req["pdf_bytes"], req["pdf_name"])
        pages = max(1, doc.full_text.count("[Page "))
        status.write(f"Read {pages} pages ({doc.word_count:,} words).")
        if doc.truncated:
            status.write("It's a long one, so we used the first 120,000 words.")
        status.write("Finding the key ideas and how they connect. This usually takes 10 to 20 seconds...")
        ext, cycles = extract_concept_graph(doc.full_text, api_key, DEFAULT_GEMINI_MODEL)
        return _remember_result(
            key, {"ext": ext, "cycles": cycles, "source_text": doc.full_text, "source_type": "pdf", "source_url": ""}
        )
    if kind == "youtube":
        status.write("Watching the video and finding the key ideas. This usually takes 15 to 30 seconds...")
        ext, cycles = extract_concept_graph_from_youtube(req["value"], api_key, DEFAULT_GEMINI_MODEL)
        return _remember_result(
            key, {"ext": ext, "cycles": cycles, "source_text": "", "source_type": "youtube", "source_url": req["value"]}
        )
    if kind == "url":
        status.write("Opening the link...")
        doc = ingest_url(req["value"])
        what = "PDF" if doc.source_type == "pdf" else "page"
        status.write(f"Read the {what} ({doc.word_count:,} words).")
        status.write("Finding the key ideas and how they connect. This usually takes 10 to 20 seconds...")
        ext, cycles = extract_concept_graph(doc.full_text, api_key, DEFAULT_GEMINI_MODEL)
        # A link straight to a PDF is labeled "PDF" but keeps its link to the original
        source_type = "pdf" if doc.source_type == "pdf" else "url"
        return _remember_result(
            key,
            {"ext": ext, "cycles": cycles, "source_text": doc.full_text, "source_type": source_type, "source_url": req["value"]},
        )
    doc = ingest_pasted_text(req["value"], (req.get("title") or "").strip() or "My reading")
    status.write(f"Read {doc.word_count:,} words. Finding the key ideas and how they connect...")
    ext, cycles = extract_concept_graph(doc.full_text, api_key, DEFAULT_GEMINI_MODEL)
    user_title = (req.get("title") or "").strip()
    if user_title:
        # A title the reader typed beats the one the AI suggests
        ext.doc_title = user_title[:120]
    return _remember_result(
        key, {"ext": ext, "cycles": cycles, "source_text": doc.full_text, "source_type": "text", "source_url": ""}
    )


def _run_pending_build() -> None:
    req = ss.pending_build
    api_key = _resolve_api_key()
    if not api_key:
        ss.pending_build = None
        st.error(MISSING_KEY_MSG)
        return
    label = BUILD_LABELS[req["kind"]].format(name=req.get("pdf_name") or "your PDF")
    result = None
    error = None
    with st.status(label, expanded=True) as status:
        try:
            key = _request_key(req)
            if key in ss.build_cache:
                status.write("Picking up where we left off...")
                result = ss.build_cache[key]
            else:
                result = _extract_for_request(req, api_key, status)
            ext = result["ext"]
            matched = sum(1 for n in ext.nodes if n.quote_verified)
            if result["source_type"] == "youtube":
                status.write(f"Found {len(ext.nodes)} key ideas, each linked to a moment in the video.")
            else:
                status.write(f"Found {len(ext.nodes)} key ideas and matched {matched} of them to an exact quote.")
            status.update(label="Your map is ready", state="complete")
        except Exception as exc:  # Streamlit reruns use BaseException, so they pass through untouched
            error = exc
            status.update(label="We couldn't build this map", state="error")
    ss.pending_build = None
    if error is not None:
        st.error(_friendly_error(error, is_youtube=req["kind"] == "youtube"))
        return
    _load_document(result["ext"], result["source_text"], result["cycles"], result["source_type"], result["source_url"])
    st.rerun()


# ---------------------------------------------------------------------------
# Landing page: one obvious place to start, one button to build
# ---------------------------------------------------------------------------
def render_landing() -> None:
    st.markdown("<style>.block-container { max-width: 1180px; }</style>", unsafe_allow_html=True)
    nonce = int(ss.uploader_nonce)
    _keep_plan_settings()

    top_l, top_r = st.columns([3, 1.2], vertical_alignment="center")
    with top_l:
        st.markdown(topbar_html(tagline=""), unsafe_allow_html=True)
    with top_r:
        if ss.extraction is not None:
            st.button(
                "Back to your map",
                icon=":material/arrow_back:",
                key="back_to_map",
                on_click=_go_workspace,
                use_container_width=True,
            )

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown(landing_hero_html(), unsafe_allow_html=True)
        with st.container(key="upload_card"):
            with st.form("build_form", border=False, enter_to_submit=True):
                st.markdown('<div class="cg-card-label">Upload a PDF to get started</div>', unsafe_allow_html=True)
                uploaded = st.file_uploader(
                    "Upload a PDF",
                    type=["pdf"],
                    key=f"src_pdf_{nonce}",
                    label_visibility="collapsed",
                )
                st.markdown('<div class="cg-or">or paste a link</div>', unsafe_allow_html=True)
                link = st.text_input(
                    "Web article, PDF, or YouTube link",
                    key=f"src_link_{nonce}",
                    placeholder="https://... an article, PDF, or YouTube link",
                    label_visibility="collapsed",
                )
                with st.expander("Or paste text instead"):
                    pasted_title = st.text_input("Title (optional)", key=f"src_title_{nonce}", placeholder="My reading")
                    pasted = st.text_area(
                        "Text",
                        key=f"src_text_{nonce}",
                        height=140,
                        placeholder="Paste a chapter, article, or transcript",
                        label_visibility="collapsed",
                    )
                submitted = st.form_submit_button(
                    "Build my map",
                    type="primary",
                    icon=":material/arrow_forward:",
                    icon_position="right",
                    use_container_width=True,
                )
        status_slot = st.container()
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key="sample_row"):
            st.markdown('<div class="cg-hint">No document handy?</div>', unsafe_allow_html=True)
            st.button(
                "Try a sample reading",
                icon=":material/play_circle:",
                key="try_sample",
                on_click=_load_sample,
            )
    with right:
        st.markdown('<div style="height: 64px"></div>', unsafe_allow_html=True)
        st.markdown(landing_preview_html(), unsafe_allow_html=True)

    st.markdown(how_it_works_html(), unsafe_allow_html=True)
    st.markdown(
        '<div class="cg-footer-note">Your files stay in this browser session and are never stored. '
        "ConceptGPS is a Stanford CS221 class project.</div>",
        unsafe_allow_html=True,
    )

    if submitted:
        kind, value = pick_source(uploaded.name if uploaded is not None else None, link, pasted)
        if kind is None:
            status_slot.warning(value)
        elif kind == "pdf":
            _queue_build("pdf", value, pdf_name=uploaded.name, pdf_bytes=uploaded.getvalue())
        else:
            _queue_build(kind, value, title=pasted_title)
    if ss.pending_build:
        with status_slot:
            _run_pending_build()


# ---------------------------------------------------------------------------
# Workspace: plan your route, see it on the map, then study step by step
# ---------------------------------------------------------------------------
def _render_quiz(ext, weights: dict[str, float]) -> None:
    if ss.last_feedback:
        was_right, message = ss.last_feedback
        if was_right:
            st.success(f"Correct. {message}")
        else:
            st.info(f"Not quite. {message}")

    recs = rank_diagnostic_questions(ext, ss.self_ratings, ss.quiz_answers, weights)
    if not recs:
        st.success("You've answered every question. Your route above already reflects your answers.")
    else:
        top = recs[0]
        q = top.question
        if top.downstream_reach > 0:
            noun = "idea" if top.downstream_reach == 1 else "ideas"
            st.caption(f"This question also tells us about {top.downstream_reach} related {noun} on your map.")
        choice_key = f"choice_{q.id}"
        st.radio(f"**{q.question}**", q.options, index=None, key=choice_key)
        st.button(
            "Check my answer",
            type="primary",
            key=f"check_{q.id}",
            disabled=ss.get(choice_key) is None,
            on_click=_check_answer,
            args=(q.id, choice_key),
        )
    if ss.quiz_answers:
        answered = len(ss.quiz_answers)
        correct = sum(1 for v in ss.quiz_answers.values() if v)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Answered {answered} · correct {correct}")
            st.button("Start over", key="reset_quiz", type="tertiary", on_click=_reset_quiz)


def _render_feedback(ext, plan, goal_mode: str, budget_minutes: int, marginals: dict[str, float]) -> None:
    verified_count = sum(1 for n in ext.nodes if n.quote_verified)
    with st.expander(
        "Help improve ConceptGPS: share 1-minute feedback for a Stanford CS221 class study",
        key="feedback_box",
        on_change="rerun",
    ):
        st.caption(
            "Submitting saves anonymized session numbers and your comments for the researcher. "
            "No document text or personal details are stored."
        )
        elapsed_sec = int(time.time() - (ss.session_start or time.time()))
        mastered_count = sum(1 for p in marginals.values() if p >= MASTERY_THRESHOLD)

        with st.form("study_feedback_form"):
            consent_ok = st.checkbox(
                "Voluntary consent: I agree to share my anonymized interaction metrics and feedback for a Stanford CS221 class project. I can stop anytime.",
                value=False,
            )
            c1, c2 = st.columns(2)
            with c1:
                participant_id = st.text_input("Anonymous nickname or initials (e.g. Friend-A)", placeholder="Friend-A")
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
                placeholder="e.g., Seeing what to learn first, or the exact quotes behind each idea",
                height=75,
            )
            what_improve = st.text_area(
                "What felt confusing, slow, or worth improving?",
                placeholder="e.g., Anything unclear in the map or the study steps",
                height=75,
            )
            submitted = st.form_submit_button("Submit feedback", type="primary", use_container_width=True)

        if submitted:
            if not consent_ok:
                st.error("Please check the voluntary consent box before submitting.")
            else:
                nick = participant_id.strip() or "Anonymous"
                row = {
                    "participant_id": nick,
                    "consent_given": True,
                    "doc_title": ext.doc_title,
                    "source_type": ss.source_type,
                    "goal_mode": goal_mode,
                    "budget_minutes": budget_minutes,
                    "n_concepts": len(ext.nodes),
                    "n_prereq_edges": len(ext.edges),
                    "quotes_verified": verified_count,
                    "quiz_answered": len(ss.quiz_answers),
                    "quiz_correct": sum(1 for v in ss.quiz_answers.values() if v),
                    "overconfident_gaps_caught": ss.gaps_caught,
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
                row_id, _ = save_response(row, st_secrets=secrets_obj)
                ss.submitted_id = row_id
                st.success(f"Thank you, {nick}! Your feedback was saved for the researcher.")


def _step_details_html(node, is_video: bool) -> str:
    """The example and the source quote for one study step."""
    source_bits = ""
    if is_video:
        secs = timestamp_to_seconds(node.source_location)
        if secs is not None and ss.source_url:
            sep = "&" if "?" in ss.source_url else "?"
            source_bits = (
                f' &middot; <a href="{html.escape(ss.source_url)}{sep}t={secs}s" target="_blank" '
                f'rel="noopener">Watch at {html.escape(node.source_location)}</a>'
            )
        where = f"Said around {node.source_location}"
    else:
        where = (
            f"From {node.source_location}"
            if node.quote_verified
            else f"Check {node.source_location} ({int(node.quote_match_score * 100)}% match)"
        )
    return (
        f'<div class="cg-practice"><b>In practice:</b> {html.escape(node.example)}</div>'
        f'<div class="cg-quote">&ldquo;{html.escape(node.source_quote)}&rdquo; '
        f'<span class="cg-quote-src">{html.escape(where)}</span>{source_bits}</div>'
    )


def render_workspace() -> None:
    _keep_plan_settings()
    ext = ss.extraction
    doc_seq = int(ss.doc_seq)
    g = build_nx_dag(ext)
    topo_ids = [nid for nid in nx.topological_sort(g)]
    node_by_id = {n.id: n for n in ext.nodes}
    title_of = lambda nid: node_by_id[nid].title  # noqa: E731
    total_minutes = sum(n.read_minutes for n in ext.nodes)
    slider_max = max(60, total_minutes + 5)
    is_video = ss.source_type == "youtube"

    # Top bar with an always-visible way to start over with a new document
    top_l, top_r = st.columns([3.2, 1], vertical_alignment="center")
    with top_l:
        st.markdown(topbar_html(), unsafe_allow_html=True)
    with top_r:
        st.button(
            "New document",
            icon=":material/upload_file:",
            key="new_doc",
            on_click=_go_landing,
            use_container_width=True,
        )
    if ss.just_built:
        st.toast(ss.just_built, icon=":material/check_circle:")
        ss.just_built = ""

    matched = sum(1 for n in ext.nodes if n.quote_verified)
    # Total study time lives in the route summary below, so the header keeps to what was found
    facts = [
        (f"{len(ext.nodes)} key ideas", False),
        (
            f"{matched} of {len(ext.nodes)} ideas linked to a moment in the video"
            if is_video
            else f"{matched} of {len(ext.nodes)} ideas matched to an exact quote",
            matched == len(ext.nodes),
        ),
    ]
    link_label = "Watch the video" if is_video else "Open the original"
    st.markdown(
        doc_header_html(
            SOURCE_LABELS.get(ss.source_type, "Reading"),
            ext.doc_title,
            ext.doc_thesis,
            facts,
            ss.source_url,
            link_label,
        ),
        unsafe_allow_html=True,
    )

    # ---- 1. Plan your route ----
    # Section titles carry no extra subtitle: the labels inside each card already say what to do
    st.markdown(section_html(1, "Plan your route"), unsafe_allow_html=True)
    with st.container(border=True, key="plan_card"):
        c_goal, c_time = st.columns([1.3, 1], gap="large")
        with c_goal:
            goal_key = (
                st.segmented_control(
                    "What do you want from this?",
                    GOAL_KEYS,
                    format_func=lambda k: GOAL_LABELS[k],
                    key="goal_key",
                    required=True,
                )
                or "big"
            )
            focus_node_id = None
            if goal_key == "focus":
                focus_key = f"focus_target_{doc_seq}"
                if ss.get(focus_key) not in node_by_id:
                    ss[focus_key] = default_focus_node(ext)
                focus_node_id = st.selectbox(
                    "Which idea do you want to understand?",
                    topo_ids,
                    format_func=title_of,
                    key=focus_key,
                )
            goal_desc_slot = st.empty()

        st.markdown('<div style="height:1px;background:#eef2f7;margin:6px 0 10px 0;"></div>', unsafe_allow_html=True)
        known_key = _known_key()
        if known_key not in ss:
            ss[known_key] = []
        known_ids = (
            st.pills(
                "Already know some of these? Tap them to skip them.",
                topo_ids,
                format_func=title_of,
                selection_mode="multi",
                key=known_key,
            )
            or []
        )

        # Turn what the reader told us into evidence for the Bayesian mastery model
        known_set = set(known_ids)
        added_back = [nid for nid in ss.added_back_ids if nid not in known_set]
        ratings = {
            n.id: ("Know it" if n.id in known_set else ("New to me" if n.id in added_back else "Shaky"))
            for n in ext.nodes
        }
        ss.self_ratings = ratings
        quiz_known = _quiz_known_ids(ext)
        marginals = dict(compute_exact_marginals(ext, ratings, ss.quiz_answers))
        # Ideas the reader tapped or answered right are skipped; ideas they chose to keep stay in
        for nid in known_set | quiz_known:
            marginals[nid] = max(marginals[nid], 0.99)
        for nid in added_back:
            marginals[nid] = min(marginals[nid], 0.5)

        rec_minutes = {
            "big": suggested_minutes(ext, marginals, GOAL_ENGINE["big"]),
            "all": suggested_minutes(ext, marginals, GOAL_ENGINE["all"]),
            "focus": suggested_minutes(ext, marginals, GOAL_ENGINE["focus"], focus_node_id),
        }
        rec = rec_minutes[goal_key]
        signature = (doc_seq, goal_key, focus_node_id)
        if ss.last_goal_signature != signature:
            # Each goal starts at its suggested time; the goal line below says how long that is
            ss.budget_minutes = max(4, min(slider_max, rec))
            ss.last_goal_signature = signature

        with c_time:
            ss.budget_minutes = max(4, min(slider_max, int(ss.budget_minutes)))
            budget_minutes = st.slider(
                "How much time do you have?",
                min_value=4,
                max_value=slider_max,
                step=1,
                key="budget_minutes",
                format="%d min",
            )
            time_hint_slot = st.container()

        goal_mode = GOAL_ENGINE[goal_key]
        weights = goal_weights(ext, goal_mode=goal_mode, focus_node_id=focus_node_id)
        still_to_learn = [
            nid for nid in topo_ids if weights.get(nid, 1.0) > 0 and marginals.get(nid, 0.5) < MASTERY_THRESHOLD
        ]
        if still_to_learn:
            plan = plan_reading_path(ext, marginals, weights, budget_minutes=budget_minutes)
        else:
            # The reader already knows everything this goal needs. Show an empty route
            # instead of the planner's fallback, which would list ideas they just marked as known.
            plan = ReadingPlan(
                ordered_ids=[],
                total_minutes=0,
                expected_gain=0.0,
                prereq_violations=0,
                linear_baseline_gain=0.0,
                greedy_no_prereq_gain=0.0,
                greedy_no_prereq_violations=0,
            )
        path_set = set(plan.ordered_ids)

        focus_title = title_of(focus_node_id) if focus_node_id else ""
        about = f" About {rec_minutes[goal_key]} min." if still_to_learn else " You already know what it needs."
        if goal_key == "big":
            goal_desc = f"The core argument first, in the least time.{about}"
            goal_phrase = "get the big picture"
        elif goal_key == "all":
            goal_desc = f"Every idea, from the basics up.{about}"
            goal_phrase = "learn everything in it"
        else:
            goal_desc = f"Only what you need to understand {focus_title}.{about}"
            goal_phrase = f"understand {focus_title}"
        goal_desc_slot.markdown(f'<div class="cg-goal-desc">{html.escape(goal_desc)}</div>', unsafe_allow_html=True)

        with time_hint_slot:
            if (
                goal_key == "focus"
                and focus_node_id
                and focus_node_id not in path_set
                and marginals.get(focus_node_id, 0.5) < MASTERY_THRESHOLD
            ):
                chain_minutes, _ = focus_chain(ext, marginals, focus_node_id)
                st.markdown(
                    f'<div class="cg-hint">Reaching <b>{html.escape(focus_title)}</b> takes about '
                    f"<b>{chain_minutes} min</b> with its basics.</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Use {chain_minutes} min",
                    key="use_focus_minutes",
                    type="tertiary",
                    icon=":material/schedule:",
                    on_click=_set_budget,
                    args=(min(slider_max, chain_minutes),),
                )
            elif goal_key in ("big", "all") and budget_minutes < rec - 1:
                st.markdown(
                    f'<div class="cg-hint">This goal needs about <b>{rec} min</b>. '
                    f"With {budget_minutes} min your route stops early.</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    f"Use {rec} min",
                    key="use_rec_minutes",
                    type="tertiary",
                    icon=":material/schedule:",
                    on_click=_set_budget,
                    args=(min(slider_max, rec),),
                )

        evidence = known_set | quiz_known
        inferred = [
            nid
            for nid in topo_ids
            if nid not in path_set and marginals.get(nid, 0.5) >= MASTERY_THRESHOLD and nid not in evidence
        ]
        if inferred:
            # The guess runs backward: an idea you know suggests you know the basics it builds on.
            # The guessed ideas appear once, as buttons, rather than in the sentence and again on buttons.
            inferred_set = set(inferred)
            sources = [nid for nid in topo_ids if nid in evidence and nx.ancestors(g, nid) & inferred_set]
            if sources:
                shown = [title_of(nid) for nid in sources[:2]]
                verb = "it builds" if len(shown) == 1 else "they build"
                lead = (
                    f"Since you know <b>{html.escape(join_titles(shown))}</b>, you probably know the ideas {verb} on, "
                    "so your route skips them."
                )
            else:
                lead = "From what you told us, you probably know these ideas too, so your route skips them."
            with st.container(key="infer_box"):
                st.markdown(
                    f'<div class="cg-infer-text">{lead} Tap any you still want to study.</div>',
                    unsafe_allow_html=True,
                )
                with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                    for nid in inferred[:6]:
                        st.button(
                            title_of(nid),
                            key=f"addback_{nid}",
                            type="secondary",
                            icon=":material/add:",
                            help="Put it back in your route",
                            on_click=_add_back,
                            args=(nid,),
                        )
        if known_set:
            st.button(
                "Clear what I know",
                key="clear_known",
                type="tertiary",
                icon=":material/close:",
                on_click=_clear_known,
            )

        # A key plus state tracking keeps the box open after "Check my answer", even when
        # the "probably know" note appears above it and shifts the layout
        with st.expander(
            "Not sure what you know? Take a quick check",
            key=f"quiz_box_{doc_seq}",
            on_change="rerun",
        ):
            _render_quiz(ext, weights)

    # ---- 2. Your route ----
    st.markdown(section_html(2, "Your route"), unsafe_allow_html=True)
    st.markdown(
        route_summary_html(
            len(plan.ordered_ids),
            plan.total_minutes,
            total_minutes,
            len(ext.nodes),
            goal_phrase,
            nothing_left=not still_to_learn,
        ),
        unsafe_allow_html=True,
    )
    done_set = {nid for nid in ss.done_ids if nid in path_set}
    map_height = recommended_iframe_height(ext)
    dag_html = render_concept_dag_html(
        ext,
        marginals,
        plan.ordered_ids,
        height_px=map_height,
        source_type=ss.source_type,
        focus_node_id=focus_node_id,
        source_url=ss.source_url,
        done_ids=done_set,
        inferred_known_ids=set(inferred),
    )
    if hasattr(st, "iframe"):
        st.iframe(dag_html, height=map_height + 14)
    else:
        components.html(dag_html, height=map_height + 14, scrolling=True)

    # ---- 3. Study step by step ----
    st.markdown(section_html(3, "Study step by step"), unsafe_allow_html=True)
    steps = plan.ordered_ids
    remaining_unknown = [
        nid for nid in topo_ids if nid not in path_set and marginals.get(nid, 0.5) < MASTERY_THRESHOLD
    ]
    known_list = [nid for nid in topo_ids if nid not in path_set and marginals.get(nid, 0.5) >= MASTERY_THRESHOLD]
    if steps:
        progress_l, progress_r = st.columns([3.0, 1.4], vertical_alignment="bottom", gap="large")
        with progress_l:
            st.markdown(
                f'<div class="cg-progress-text"><b>{len(done_set)} of {len(steps)}</b> steps done</div>',
                unsafe_allow_html=True,
            )
            st.progress(len(done_set) / len(steps))
        with progress_r:
            goal_name = GOAL_NAMES[goal_key] + (f": {focus_title}" if goal_key == "focus" and focus_title else "")
            notes = gather_notes(
                ext,
                steps,
                goal_name,
                plan.total_minutes,
                done_ids=done_set,
                source_label=SOURCE_LABELS.get(ss.source_type, "Reading"),
                source_type=ss.source_type,
                source_url=ss.source_url,
                known_ids=known_list,
                later_ids=remaining_unknown,
            )
            st.markdown('<div class="cg-dl-label">Download your notes</div>', unsafe_allow_html=True)
            with st.container(horizontal=True, gap="small"):
                # The files are built only when a button is clicked, so planning stays fast
                st.download_button(
                    "Word",
                    data=lambda: build_notes_docx(notes),
                    file_name=notes_filename(notes, "docx"),
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    icon=":material/description:",
                    key="dl_docx",
                    on_click="ignore",
                    width="stretch",
                )
                st.download_button(
                    "PDF",
                    data=lambda: build_notes_pdf(notes),
                    file_name=notes_filename(notes, "pdf"),
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    key="dl_pdf",
                    on_click="ignore",
                    width="stretch",
                )

    if steps and len(done_set) == len(steps):
        st.markdown(finish_html(len(steps), plan.total_minutes), unsafe_allow_html=True)
        if remaining_unknown and goal_key != "all":
            extra_minutes = sum(node_by_id[nid].read_minutes for nid in remaining_unknown)
            st.button(
                f"Keep going: add the other {len(remaining_unknown)} ideas (about {extra_minutes} min)",
                key="keep_going",
                type="primary",
                on_click=_keep_going,
            )
        st.caption("Part of the class study? The 1-minute feedback form is at the bottom of the page.")

    # An empty route is explained once, in the route summary above, so nothing is repeated here
    upcoming = next((nid for nid in steps if nid not in done_set), None)
    for step_num, nid in enumerate(steps, start=1):
        node = node_by_id[nid]
        if nid in done_set:
            with st.container(border=True, key=f"stepdone_{nid}"):
                with st.container(
                    horizontal=True,
                    vertical_alignment="center",
                    horizontal_alignment="distribute",
                    key=f"donerow_{nid}",
                ):
                    st.markdown(done_row_html(step_num, node.title, node.read_minutes), unsafe_allow_html=True)
                    st.button("Undo", key=f"btn_undo_{nid}", type="tertiary", icon=":material/undo:", on_click=_undo_done, args=(nid,))
            continue

        is_next = nid == upcoming
        with st.container(border=True, key=f"upnext_{nid}" if is_next else f"stepcard_{nid}"):
            st.markdown(
                step_header_html(step_num, node.title, node.read_minutes, is_next, nid == focus_node_id),
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="cg-step-summary">{html.escape(node.summary)}</div>', unsafe_allow_html=True)
            details = _step_details_html(node, is_video)
            if is_next:
                # The step you're on shows everything; later steps keep their example and quote one click away
                st.markdown(details, unsafe_allow_html=True)
            else:
                with st.expander("Example and source", key=f"more_{doc_seq}_{nid}"):
                    st.markdown(details, unsafe_allow_html=True)
            with st.container(horizontal=True, gap="small", key=f"actions_{nid}"):
                st.button(
                    "Mark done",
                    key=f"btn_done_{nid}",
                    icon=":material/check:",
                    type="primary" if is_next else "secondary",
                    on_click=_mark_done,
                    args=(nid,),
                )
                st.button(
                    "I already knew this",
                    key=f"btn_known_{nid}",
                    type="tertiary",
                    on_click=_mark_known,
                    args=(nid,),
                )

    st.markdown('<div style="height: 18px"></div>', unsafe_allow_html=True)
    _render_feedback(ext, plan, goal_mode, budget_minutes, marginals)


# ---------------------------------------------------------------------------
# Private researcher dashboard (?admin=1)
# ---------------------------------------------------------------------------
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
            "(For local runs, add `ADMIN_CODE=...` to `.env.local`.)"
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
    server_rows = load_all_responses(st_secrets=secrets_obj, include_remote=False)
    if st.button("Refresh Responses"):
        st.rerun()

    # Say plainly whether responses survive a restart. Streamlit Cloud clears the server copy on a
    # reboot, a long idle sleep, or a redeploy, so the Gist backup is the only copy that lasts.
    backup = backup_status(secrets_obj)
    if backup["state"] == "on":
        st.success(
            f"Backup is on: {backup['backup_rows']} responses are saved in your private GitHub Gist, "
            "so they survive app restarts."
        )
        if LAST_BACKUP and not LAST_BACKUP.get("ok", True):
            st.error(
                f"The response saved at {LAST_BACKUP.get('at', '?')} didn't reach the backup. "
                "Check that the token can write Gists, then download the CSV below."
            )
    else:
        reason = backup["detail"] or "not set up"
        held = f"The {len(server_rows)} responses below live" if server_rows else "Responses saved here live"
        st.warning(
            f"Backup is off ({reason}). {held} only on this server and "
            "disappear when the app restarts (a reboot, a long idle sleep, or a redeploy). Download the CSV "
            "after every session. To keep them safe, add `STUDY_GIST_ID` and `STUDY_GH_TOKEN` (a GitHub token "
            "that can write Gists) under Manage app → Settings → Secrets."
        )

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


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
_init_state()

if str(st.query_params.get("admin", "")).strip().lower() in ("1", "true", "yes"):
    _render_researcher_view()
    st.stop()

if ss.view == "workspace" and ss.extraction is not None:
    render_workspace()
else:
    render_landing()
