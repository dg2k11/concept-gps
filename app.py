"""ConceptGPS — Interactive Diagnostic & Goal-Driven Mental Map (Streamlit App)."""

from __future__ import annotations

import hmac
import inspect
import os
import time

import streamlit as st
import streamlit.components.v1 as components

from cs221_engine import (
    MASTERY_THRESHOLD,
    RATING_LIKELIHOOD,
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
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 100%;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state() -> None:
    defaults = {
        "extraction": None,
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
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_map(
    extraction,
    source_text: str,
    cycles_broken: int = 0,
    source_type: str = "demo",
    source_url: str = "",
) -> None:
    st.session_state.extraction = extraction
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

st.title("ConceptGPS")
st.caption(
    "Upload a PDF, or paste a web article or YouTube link, to get a clear visual map of the key ideas "
    "and a step-by-step plan tailored to your time."
)
st.markdown(
    """
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;
                padding:10px 14px;margin:2px 0 12px 0;background:#f8fafc;
                border:1px solid #e2e8f0;border-radius:10px;font-size:13px;color:#334155;">
      <div><b>1. Load content</b><br/><span style="color:#64748b;">PDF, web article, or YouTube link</span></div>
      <div><b>2. Explore the map</b><br/><span style="color:#64748b;">Click any box for takeaway &amp; source</span></div>
      <div><b>3. Personalize</b><br/><span style="color:#64748b;">1-min check tailors your path</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: Document / Video Input, Goal, and Time Budget (Zero User API Keys)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Pick What to Learn")
    api_key = _resolve_api_key()
    model_name = DEFAULT_GEMINI_MODEL

    input_mode = st.radio(
        "Choose input",
        ["Upload PDF", "Web Page or YouTube URL", "Paste Text", "Sample Reading"],
        index=0,
    )

    if input_mode == "Upload PDF":
        uploaded = st.file_uploader("Upload a PDF (up to 400 pages / 50 MB)", type=["pdf"])
        if st.button("Build My Map", type="primary", use_container_width=True):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
            elif not uploaded:
                st.error("Upload a PDF file first.")
            else:
                with st.spinner("Reading PDF and building your concept map (~6-15s)..."):
                    try:
                        doc = ingest_pdf_bytes(uploaded.read(), uploaded.name)
                        ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                        _reset_map(ext, doc.full_text, cycles, source_type="pdf")
                        if doc.truncated:
                            st.info("Very long PDF was trimmed to the first 120,000 words (~400 pages).")
                        st.rerun()
                    except Exception as exc:
                        st.error(_friendly_error(exc))

    elif input_mode == "Web Page or YouTube URL":
        url = st.text_input(
            "Article or YouTube link",
            placeholder="https://www.youtube.com/watch?v=... or article URL",
        )
        st.caption("Works with public articles, blog posts, and public YouTube videos.")
        if st.button("Build My Map", type="primary", use_container_width=True):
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
                    with st.spinner("Watching YouTube video and building your concept map (~12-20s)..."):
                        try:
                            ext, cycles = extract_concept_graph_from_youtube(yt_url, api_key, model_name)
                            _reset_map(ext, "", cycles, source_type="youtube", source_url=yt_url)
                            st.rerun()
                        except Exception as exc:
                            st.error(_friendly_error(exc, is_youtube=True))
                else:
                    with st.spinner("Reading web page and building your concept map (~6-10s)..."):
                        try:
                            doc = ingest_url(url)
                            ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                            _reset_map(ext, doc.full_text, cycles, source_type="url", source_url=url.strip())
                            st.rerun()
                        except Exception as exc:
                            st.error(_friendly_error(exc))

    elif input_mode == "Paste Text":
        pasted_title = st.text_input("Title (optional)", value="My Reading")
        pasted = st.text_area("Paste text from a book, article, or transcript", height=160)
        if st.button("Build My Map", type="primary", use_container_width=True):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
            else:
                yt_inline = canonical_youtube_url(pasted) if len(pasted.split()) == 1 else None
                if yt_inline:
                    with st.spinner("Watching YouTube video and building your concept map (~12-20s)..."):
                        try:
                            ext, cycles = extract_concept_graph_from_youtube(yt_inline, api_key, model_name)
                            _reset_map(ext, "", cycles, source_type="youtube", source_url=yt_inline)
                            st.rerun()
                        except Exception as exc:
                            st.error(_friendly_error(exc, is_youtube=True))
                else:
                    with st.spinner("Building your concept map (~6s)..."):
                        try:
                            doc = ingest_pasted_text(pasted, pasted_title)
                            ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                            _reset_map(ext, doc.full_text, cycles, source_type="text")
                            st.rerun()
                        except Exception as exc:
                            st.error(_friendly_error(exc))

    else:
        if st.button("Load Sample Reading", type="primary", use_container_width=True):
            ext, text = load_demo_graph()
            _reset_map(ext, text, cycles_broken=0, source_type="demo")
            st.rerun()

    st.divider()
    st.header("2. Goal & Time Budget")
    goal_mode = st.selectbox(
        "How do you want to learn this?",
        ["Get the big picture fast", "Learn it thoroughly", "Focus on one specific idea"],
    )
    focus_node_id = None
    if st.session_state.extraction and goal_mode == "Focus on one specific idea":
        options_map = {n.title: n.id for n in st.session_state.extraction.nodes}
        chosen_title = st.selectbox("Which idea do you want to focus on?", list(options_map.keys()))
        focus_node_id = options_map[chosen_title]

    budget_minutes = st.slider(
        "How much time do you have? (minutes)",
        min_value=4,
        max_value=60,
        value=10,
        step=1,
    )

    st.divider()
    st.caption(
        "Privacy note: Uploaded files and links stay in memory for this session only and are never saved. "
        "Any quote marked to double-check can be verified directly in the source."
    )

# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------
ext = st.session_state.extraction
if ext is None:
    ext, text = load_demo_graph()
    _reset_map(ext, text, cycles_broken=0, source_type="demo")
    ext = st.session_state.extraction

weights = goal_weights(ext, goal_mode=goal_mode, focus_node_id=focus_node_id)
marginals = compute_exact_marginals(ext, st.session_state.self_ratings, st.session_state.quiz_answers)
plan = plan_reading_path(ext, marginals, weights, budget_minutes=budget_minutes)
node_by_id = {n.id: n for n in ext.nodes}

# Header summary & plain-English overview cards
st.subheader(ext.doc_title)
st.write(ext.doc_thesis)
if st.session_state.source_type == "youtube" and st.session_state.source_url:
    st.caption(f"Source: [Open original YouTube video]({st.session_state.source_url})")
elif st.session_state.source_type == "url" and st.session_state.source_url:
    st.caption(f"Source: [Open original web page]({st.session_state.source_url})")

verified_count = sum(1 for n in ext.nodes if n.quote_verified)
cov_delta = plan.coverage_pct - plan.linear_coverage_pct
grounding_note = "video timestamps" if st.session_state.source_type == "youtube" else "quotes checked"
_has_delta_arrow = "delta_arrow" in inspect.signature(st.metric).parameters
_no_arrow = {"delta_arrow": "off"} if _has_delta_arrow else {}

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Key Ideas",
    f"{len(ext.nodes)} ideas",
    delta=f"{len(ext.edges)} connections",
    delta_color="off",
    help="Main ideas extracted from your source, laid out from basics on the left to advanced takeaways on the right.",
    **_no_arrow,
)
m2.metric(
    "Source Check",
    f"{verified_count} of {len(ext.nodes)}",
    delta=grounding_note,
    delta_color="off",
    help="Each idea is tied back to an exact quote or video timestamp from the original source so you can double-check it.",
    **_no_arrow,
)
m3.metric(
    "Your Plan",
    f"{len(plan.ordered_ids)} steps",
    delta=f"{plan.total_minutes} of {budget_minutes} min",
    delta_color="off",
    help="The best order of steps that fits inside your available time without skipping foundational basics.",
    **_no_arrow,
)
m4.metric(
    "Plan Coverage",
    f"{plan.coverage_pct}%",
    delta=f"{cov_delta:+d}% vs straight read" if cov_delta != 0 else "0 skipped basics",
    delta_color="normal" if cov_delta != 0 else "off",
    help="Share of the important ideas you do not know yet that your timed plan covers, without skipping any basics first.",
    **({} if cov_delta != 0 else _no_arrow),
)

# Interactive Concept Map
map_height = recommended_iframe_height(ext)
dag_html = render_concept_dag_html(
    ext,
    marginals,
    plan.ordered_ids,
    height_px=map_height,
    source_type=st.session_state.source_type,
)
components.html(dag_html, height=map_height + 16, scrolling=True)

# Three actionable tabs below the map
tab_path, tab_calibrate, tab_study = st.tabs(
    ["1. Your Step-by-Step Plan", "2. Personalize Map (1-Min Check)", "3. Share Feedback (1 min)"]
)

with tab_path:
    if not plan.ordered_ids:
        st.success(
            "You already know all the main ideas here (75%+ familiar), or your time budget is shorter than the quickest step."
        )
    else:
        jump_note = ""
        if plan.greedy_no_prereq_violations > 0:
            jump_note = (
                f" Jumping straight to highlights without checking basics first would cause "
                f"**{plan.greedy_no_prereq_violations}** confusing jumps."
            )
        st.markdown(
            f"**Your {plan.total_minutes}-minute study plan** (fits your {budget_minutes}-minute budget). "
            f"Steps are ordered from foundational basics to bigger takeaways so nothing feels out of order.{jump_note}"
        )
        for step_num, nid in enumerate(plan.ordered_ids, start=1):
            node = node_by_id[nid]
            p = marginals[nid]
            with st.expander(
                f"Step {step_num}: {node.title}  —  {node.read_minutes} min  |  {int(round(p * 100))}% familiar",
                expanded=(step_num <= 2),
            ):
                st.write(node.summary)
                st.markdown(f"**In practice:** {node.example}")
                if st.session_state.source_type == "youtube":
                    secs = timestamp_to_seconds(node.source_location)
                    if secs is not None and st.session_state.source_url:
                        st.markdown(
                            f"[▶ Jump to {node.source_location} in the YouTube video]({st.session_state.source_url}&t={secs}s)"
                        )
                    if node.quote_verified:
                        st.success(f'Spoken around {node.source_location}: "{node.source_quote}"')
                    else:
                        st.warning(f'Check video around {node.source_location}: "{node.source_quote}"')
                else:
                    if node.quote_verified:
                        st.success(f'From {node.source_location}: "{node.source_quote}"')
                    else:
                        st.warning(
                            f'Check {node.source_location} ({int(node.quote_match_score * 100)}% match): '
                            f'"{node.source_quote}"'
                        )
                if st.button("Got it — mark as known", key=f"done_{nid}"):
                    st.session_state.self_ratings[nid] = "Know it"
                    st.rerun()

    with st.expander("Under the hood: CS221 AI details", expanded=False):
        st.markdown(
            f"- **Bayesian mastery network:** Models prerequisite links with a Noisy-AND Bayesian Network; "
            f"updating any topic propagates both forward to dependent ideas and backward to prerequisites.\n"
            f"- **Exact budgeted planner (Branch-and-Bound):** Weighted learning gain = `{plan.expected_gain:.2f}` "
            f"(vs. `{plan.linear_baseline_gain:.2f}` reading start-to-finish), with `{plan.prereq_violations}` "
            f"prerequisite violations (vs. `{plan.greedy_no_prereq_violations}` for a naive greedy highlight picker).\n"
            f"- **Active quiz selection:** Ranks questions by relevance-weighted Expected Information Gain (EIG) "
            f"across the entire concept graph."
        )

with tab_calibrate:
    col_rate, col_quiz = st.columns([1, 1.2])

    with col_rate:
        st.markdown("#### Step A: What do you already know?")
        st.caption("Slide any topic you already know or want to review. Connected topics on the map update automatically.")
        rating_options = list(RATING_LIKELIHOOD.keys())
        changed = False
        for node in ext.nodes:
            cur = st.session_state.self_ratings.get(node.id, "Shaky")
            new_val = st.select_slider(
                node.title,
                options=rating_options,
                value=cur,
                key=f"rate_{node.id}",
            )
            if new_val != cur:
                st.session_state.self_ratings[node.id] = new_val
                changed = True
        if changed:
            st.rerun()

    with col_quiz:
        st.markdown("#### Step B: Quick Knowledge Check")
        if st.session_state.last_feedback:
            was_right, prev_expl = st.session_state.last_feedback
            if was_right:
                st.success(f"Correct! {prev_expl}")
            else:
                st.error(f"Good catch — worth reviewing. {prev_expl}")

        recs = rank_diagnostic_questions(ext, st.session_state.self_ratings, st.session_state.quiz_answers, weights)
        if not recs:
            st.success("All check-in questions answered! Look at your updated map colors and personalized plan.")
        else:
            top = recs[0]
            q = top.question
            if top.downstream_reach > 0:
                why_msg = (
                    f"Why this question first? Checking this idea helps clarify "
                    f"**{top.downstream_reach}** connected concepts on your map at once."
                )
            else:
                why_msg = "Why this question first? Answering this resolves the biggest uncertainty left on your map."
            st.info(why_msg)
            st.caption(f"CS221 Expected Information Gain: {top.expected_info_gain:.3f} weighted bits")
            st.markdown(f"**{q.question}**")
            choice = st.radio("Choose one answer:", q.options, index=None, key=f"choice_{q.id}")
            if st.button("Check Answer", type="primary", disabled=(choice is None)):
                is_right = q.options.index(choice) == q.correct_index
                # Track surprise gap: user rated Know it, then missed the diagnostic question
                if not is_right and st.session_state.self_ratings.get(q.concept_id) == "Know it":
                    st.session_state.gaps_caught += 1
                st.session_state.quiz_answers[q.id] = is_right
                st.session_state.last_feedback = (is_right, q.explanation)
                st.rerun()

        if st.session_state.quiz_answers:
            answered_n = len(st.session_state.quiz_answers)
            correct_n = sum(1 for v in st.session_state.quiz_answers.values() if v)
            st.caption(
                f"Answered: {answered_n} | Correct: {correct_n}/{answered_n} | "
                f"Hidden gaps spotted: {st.session_state.gaps_caught}"
            )
            if st.button("Reset Answers"):
                st.session_state.quiz_answers = {}
                st.session_state.last_feedback = None
                st.session_state.gaps_caught = 0
                st.rerun()

with tab_study:
    st.markdown("#### Quick Study Feedback (No Login Required)")
    st.write(
        "Thank you for trying ConceptGPS for this Stanford CS221 class project! "
        "Submitting below saves your anonymized session metrics and comments directly to the researcher—no uploaded document text or personal details are saved."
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
