"""ConceptGPS — Interactive Diagnostic & Goal-Driven Mental Map (Streamlit App)."""

from __future__ import annotations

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
from graph_builder import DEFAULT_GEMINI_MODEL, extract_concept_graph, load_demo_graph
from ingest import ingest_pasted_text, ingest_pdf_bytes, ingest_url
from study_store import load_all_responses, responses_to_csv, save_response
from viz import render_concept_dag_html

st.set_page_config(page_title="ConceptGPS", page_icon="🧭", layout="wide")


def _init_state() -> None:
    defaults = {
        "extraction": None,
        "source_text": "",
        "source_type": "demo",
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
    extraction, source_text: str, cycles_broken: int = 0, source_type: str = "demo"
) -> None:
    st.session_state.extraction = extraction
    st.session_state.source_text = source_text
    st.session_state.source_type = source_type
    st.session_state.cycles_broken = cycles_broken
    st.session_state.self_ratings = {n.id: "Shaky" for n in extraction.nodes}
    st.session_state.quiz_answers = {}
    st.session_state.last_feedback = None
    st.session_state.session_start = time.time()
    st.session_state.gaps_caught = 0
    st.session_state.submitted_id = None


def _resolve_api_key() -> str:
    """Loads the server-side Gemini API key from environment variables or Streamlit Secrets."""
    candidate_names = ("GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY", "google_api_key", "API_KEY")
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


def _friendly_error(exc: Exception) -> str:
    msg = str(exc)
    if "API_KEY_INVALID" in msg or "API key not valid" in msg:
        return (
            "The server's Gemini API key was rejected (expired or invalid). "
            "App owner: update `GEMINI_API_KEY` in Streamlit Cloud → Settings → Secrets."
        )
    return f"Could not build map: {msg}"


_init_state()

st.title("ConceptGPS")
st.caption(
    "Turn any book chapter, paper, or article into a source-verified Prerequisite Concept Map "
    "with Bayesian mastery tracking and an optimal reading path."
)

# ---------------------------------------------------------------------------
# Sidebar: Document Input, Goal, and Reading Time Budget (Zero User API Keys)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Load a Reading")
    api_key = _resolve_api_key()
    model_name = DEFAULT_GEMINI_MODEL

    input_mode = st.radio(
        "Choose input",
        ["Upload PDF", "Web Page URL", "Paste Text", "Sample Reading"],
        index=0,
    )

    if input_mode == "Upload PDF":
        uploaded = st.file_uploader("Upload a PDF (up to 400 pages / 50 MB)", type=["pdf"])
        if st.button("Build Concept Map", type="primary", use_container_width=True):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
            elif not uploaded:
                st.error("Upload a PDF file first.")
            else:
                with st.spinner("Reading PDF and building verified concept map (~6-15s)..."):
                    try:
                        doc = ingest_pdf_bytes(uploaded.read(), uploaded.name)
                        ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                        _reset_map(ext, doc.full_text, cycles, source_type="pdf")
                        if doc.truncated:
                            st.info("Very long PDF was trimmed to the first 120,000 words (~400 pages).")
                        st.rerun()
                    except Exception as exc:
                        st.error(_friendly_error(exc))

    elif input_mode == "Web Page URL":
        url = st.text_input("Public article or essay URL", placeholder="https://...")
        if st.button("Build Concept Map", type="primary", use_container_width=True):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
            elif not url.strip():
                st.error("Paste a URL first.")
            else:
                with st.spinner("Fetching article and building verified concept map (~6s)..."):
                    try:
                        doc = ingest_url(url)
                        ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                        _reset_map(ext, doc.full_text, cycles, source_type="url")
                        st.rerun()
                    except Exception as exc:
                        st.error(_friendly_error(exc))

    elif input_mode == "Paste Text":
        pasted_title = st.text_input("Title (optional)", value="My Reading")
        pasted = st.text_area("Paste chapter or article text", height=160)
        if st.button("Build Concept Map", type="primary", use_container_width=True):
            if not api_key:
                st.error(
                    "Server API key is not configured yet. App owner: open Manage app → Settings → Secrets "
                    'and save `GEMINI_API_KEY = "..."`.'
                )
            else:
                with st.spinner("Building verified concept map (~6s)..."):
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
    st.header("2. Reading Goal & Budget")
    goal_mode = st.selectbox(
        "What is your goal?",
        ["Core thesis fast", "Deep mastery", "Understand a specific concept"],
    )
    focus_node_id = None
    if st.session_state.extraction and goal_mode == "Understand a specific concept":
        options_map = {n.title: n.id for n in st.session_state.extraction.nodes}
        chosen_title = st.selectbox("Target concept", list(options_map.keys()))
        focus_node_id = options_map[chosen_title]

    budget_minutes = st.slider("Available reading time (minutes)", min_value=4, max_value=30, value=10, step=1)

    st.divider()
    st.caption(
        "Privacy note: Uploaded text stays in memory for this session only and is not saved to disk. "
        "Quotes marked unverified should be checked in the source."
    )

# ---------------------------------------------------------------------------
# Main Area
# ---------------------------------------------------------------------------
ext = st.session_state.extraction
if ext is None:
    ext, text = load_demo_graph()
    _reset_map(ext, text, cycles_broken=0)
    ext = st.session_state.extraction

weights = goal_weights(ext, goal_mode=goal_mode, focus_node_id=focus_node_id)
marginals = compute_exact_marginals(ext, st.session_state.self_ratings, st.session_state.quiz_answers)
plan = plan_reading_path(ext, marginals, weights, budget_minutes=budget_minutes)
node_by_id = {n.id: n for n in ext.nodes}

# Header summary & key verification metrics
st.subheader(ext.doc_title)
st.write(ext.doc_thesis)

verified_count = sum(1 for n in ext.nodes if n.quote_verified)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Concept DAG", f"{len(ext.nodes)} nodes", delta=f"{len(ext.edges)} prereqs", delta_color="off")
m2.metric("Verified Quotes", f"{verified_count} / {len(ext.nodes)}", delta="source-pinned", delta_color="off")
m3.metric("Optimal Path", f"{len(plan.ordered_ids)} steps", delta=f"{plan.total_minutes} of {budget_minutes} min", delta_color="off")
gain_delta = plan.expected_gain - plan.linear_baseline_gain
m4.metric(
    "Expected Gain",
    f"{plan.expected_gain:.2f}",
    delta=f"{gain_delta:+.2f} vs linear",
)

# Interactive Concept Map
dag_html = render_concept_dag_html(ext, marginals, plan.ordered_ids, height_px=430)
components.html(dag_html, height=445, scrolling=False)

# Three actionable tabs below the map
tab_path, tab_calibrate, tab_study = st.tabs(
    ["1. Guided Reading Path", "2. Quick Calibration (Bayesian Quiz)", "3. Share Feedback (1 min)"]
)

with tab_path:
    if not plan.ordered_ids:
        st.success("All concepts are already above the 75% mastery threshold or your time budget is below the shortest step.")
    else:
        st.markdown(
            f"**Your {plan.total_minutes}-minute prerequisite-ordered path** "
            f"(out of {budget_minutes} min budget; greedy ignoring prerequisites would cause "
            f"**{plan.greedy_no_prereq_violations}** confusing prerequisite jumps)."
        )
        for step_num, nid in enumerate(plan.ordered_ids, start=1):
            node = node_by_id[nid]
            p = marginals[nid]
            with st.expander(
                f"Step {step_num}: {node.title}  —  {node.read_minutes} min  |  Mastery: {int(round(p * 100))}%",
                expanded=(step_num <= 2),
            ):
                st.write(node.summary)
                st.markdown(f"**Example:** {node.example}")
                if node.quote_verified:
                    st.success(f'Verified quote ({node.source_location}): "{node.source_quote}"')
                else:
                    st.warning(
                        f'Unverified quote ({node.source_location}, match {int(node.quote_match_score * 100)}%): '
                        f'"{node.source_quote}"'
                    )
                if st.button("Mark as understood", key=f"done_{nid}"):
                    st.session_state.self_ratings[nid] = "Know it"
                    st.rerun()

with tab_calibrate:
    col_rate, col_quiz = st.columns([1, 1.2])

    with col_rate:
        st.markdown("#### Step A: Quick Self-Rating")
        st.caption("Changing a prerequisite updates downstream mastery probabilities automatically.")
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
        st.markdown("#### Step B: Active Diagnostic Quiz (Max Information Gain)")
        if st.session_state.last_feedback:
            was_right, prev_expl = st.session_state.last_feedback
            if was_right:
                st.success(f"Previous answer: Correct! {prev_expl}")
            else:
                st.error(f"Previous answer: Not quite. {prev_expl}")

        recs = rank_diagnostic_questions(ext, st.session_state.self_ratings, st.session_state.quiz_answers, weights)
        if not recs:
            st.success("All diagnostic questions answered! Check the updated map colors and reading path.")
        else:
            top = recs[0]
            q = top.question
            st.info(
                f"Selected next because it maximizes expected information gain "
                f"(**{top.expected_info_gain:.3f} weighted bits**, unlocks **{top.downstream_reach}** downstream concepts)."
            )
            st.markdown(f"**{q.question}**")
            choice = st.radio("Choose one answer:", q.options, index=None, key=f"choice_{q.id}")
            if st.button("Submit Answer", type="primary", disabled=(choice is None)):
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
                f"Overconfident gaps caught: {st.session_state.gaps_caught}"
            )
            if st.button("Reset Quiz Answers"):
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
                    "How long would this reading usually take you?",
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
                "Did the map or quiz highlight a prerequisite or concept gap you might have skipped?",
                ["Yes", "No", "Not sure"],
                horizontal=True,
            )
        with c2:
            helpfulness = st.slider("How useful was the optimal reading path? (1 = low, 5 = very useful)", 1, 5, 4)
            clarity = st.slider("How easy was the concept map to follow? (1 = confusing, 5 = very clear)", 1, 5, 4)
            would_use_again = st.radio(
                "Would you use ConceptGPS on a real book chapter or long article?",
                ["Yes", "Maybe", "No"],
                horizontal=True,
            )

        what_worked = st.text_area(
            "What worked best or felt genuinely helpful?",
            placeholder="e.g., Hovering to see exact quotes, or realizing I needed concept A before B...",
            height=80,
        )
        what_improve = st.text_area(
            "What felt confusing, slow, or worth improving?",
            placeholder="e.g., Too many sliders, or wanted a shorter path...",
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
            backup_note = " (synced to cloud backup)" if sinks.get("github_gist") or sinks.get("webhook") else ""
            st.success(f"Thank you, {nick}! Your anonymized response (#{row_id}) was saved{backup_note}.")

    st.divider()
    with st.expander("Researcher Dashboard (View & Export All Submitted Responses)", expanded=False):
        expected_code = os.environ.get("ADMIN_CODE", "").strip()
        if not expected_code:
            try:
                expected_code = str(st.secrets.get("ADMIN_CODE", "")).strip()
            except Exception:
                expected_code = ""
        expected_code = expected_code or "cs221"

        entered_code = st.text_input("Researcher passcode", type="password", key="admin_passcode")
        if entered_code == expected_code:
            try:
                secrets_obj = st.secrets
            except Exception:
                secrets_obj = None
            all_rows = load_all_responses(st_secrets=secrets_obj, include_remote=True)
            if not all_rows:
                st.info("No participant submissions yet. Share your public app link and check back here.")
            else:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Participants", len(all_rows))
                avg_help = sum(float(r.get("helpfulness_rating") or 0) for r in all_rows) / len(all_rows)
                k2.metric("Avg Usefulness", f"{avg_help:.1f} / 5")
                avg_base = sum(float(r.get("baseline_usual_minutes") or 0) for r in all_rows) / len(all_rows)
                avg_app = sum(float(r.get("elapsed_seconds") or 0) for r in all_rows) / (60.0 * len(all_rows))
                base_str = f"{avg_base / 60:.1f}h" if avg_base >= 60 else f"{avg_base:.0f}m"
                k3.metric("Usual vs. App Time", f"{base_str} -> {avg_app:.1f}m")
                gaps_yes = sum(1 for r in all_rows if r.get("found_prereq_gap") == "Yes")
                k4.metric("Reported Prereq Gap", f"{gaps_yes} / {len(all_rows)}")

                st.dataframe(all_rows, use_container_width=True)
                st.download_button(
                    "Download All Responses CSV",
                    data=responses_to_csv(all_rows),
                    file_name="conceptgps_all_study_responses.csv",
                    mime="text/csv",
                    type="primary",
                )
        elif entered_code:
            st.error("Incorrect passcode.")
