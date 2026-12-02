"""ConceptGPS — Interactive Diagnostic & Goal-Driven Mental Map (Streamlit App)."""

from __future__ import annotations

import csv
import io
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
from viz import render_concept_dag_html

st.set_page_config(page_title="ConceptGPS", page_icon="🧭", layout="wide")


def _init_state() -> None:
    defaults = {
        "extraction": None,
        "source_text": "",
        "cycles_broken": 0,
        "self_ratings": {},
        "quiz_answers": {},
        "last_feedback": None,
        "session_start": None,
        "gaps_caught": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_map(extraction, source_text: str, cycles_broken: int = 0) -> None:
    st.session_state.extraction = extraction
    st.session_state.source_text = source_text
    st.session_state.cycles_broken = cycles_broken
    st.session_state.self_ratings = {n.id: "Shaky" for n in extraction.nodes}
    st.session_state.quiz_answers = {}
    st.session_state.last_feedback = None
    st.session_state.session_start = time.time()
    st.session_state.gaps_caught = 0


def _friendly_error(exc: Exception) -> str:
    msg = str(exc)
    if "API_KEY_INVALID" in msg or "API key not valid" in msg:
        return (
            "Your GEMINI_API_KEY was rejected by the Gemini API (expired or deleted project). "
            "Generate a fresh key at https://aistudio.google.com/apikey and paste it in the sidebar "
            "or update `export GEMINI_API_KEY=...` in `~/.bashrc`."
        )
    return f"Could not build map: {msg}"


_init_state()

st.title("ConceptGPS")
st.caption(
    "Turn any book chapter, paper, or article into a source-verified Prerequisite Concept Map "
    "with Bayesian mastery tracking and an optimal reading path."
)

# ---------------------------------------------------------------------------
# Sidebar: API Key, Document Input, Goal, Budget, and Study Logger
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Load a Reading")
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not env_key:
        try:
            env_key = st.secrets.get("GEMINI_API_KEY", "").strip()
        except Exception:
            env_key = ""

    input_mode = st.radio(
        "Source type", ["Sample Demo (No Key)", "Upload PDF", "Web Page URL", "Paste Text"]
    )

    with st.expander("Advanced: Model & API Key", expanded=(not bool(env_key))):
        if env_key:
            st.caption("Server Gemini API key active (optional override below).")
        override_key = st.text_input(
            "Gemini API Key override" if env_key else "Gemini API Key (needed for PDF/URL/Text)",
            value="",
            type="password",
            help="Used only in this session to extract the concept graph.",
        )
        model_name = st.selectbox(
            "Extraction model",
            ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-3.8-flash"],
            index=0,
            help="gemini-2.5-flash and gemini-3.1-flash-lite extract maps in ~6-8s; gemini-3.8-flash uses deeper reasoning.",
        )

    api_key = override_key.strip() or env_key

    if input_mode == "Sample Demo (No Key)":
        if st.button("Load Sample Reading", type="primary", use_container_width=True):
            ext, text = load_demo_graph()
            _reset_map(ext, text, cycles_broken=0)
            st.rerun()

    elif input_mode == "Upload PDF":
        uploaded = st.file_uploader("Upload a PDF (up to 25 pages)", type=["pdf"])
        if st.button("Build Concept Map", type="primary", use_container_width=True):
            if not api_key:
                st.error("Enter a Gemini API key above, or try Sample Demo.")
            elif not uploaded:
                st.error("Upload a PDF file first.")
            else:
                with st.spinner("Extracting text and building verified prerequisite DAG..."):
                    try:
                        doc = ingest_pdf_bytes(uploaded.read(), uploaded.name)
                        ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                        _reset_map(ext, doc.full_text, cycles)
                        if doc.truncated:
                            st.info("Long PDF was trimmed to the first 9,000 words for fast analysis.")
                        st.rerun()
                    except Exception as exc:
                        st.error(_friendly_error(exc))

    elif input_mode == "Web Page URL":
        url = st.text_input("Public article or essay URL", placeholder="https://...")
        if st.button("Build Concept Map", type="primary", use_container_width=True):
            if not api_key:
                st.error("Enter a Gemini API key above, or try Sample Demo.")
            elif not url.strip():
                st.error("Paste a URL first.")
            else:
                with st.spinner("Fetching article and building verified prerequisite DAG..."):
                    try:
                        doc = ingest_url(url)
                        ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                        _reset_map(ext, doc.full_text, cycles)
                        st.rerun()
                    except Exception as exc:
                        st.error(_friendly_error(exc))

    else:
        pasted_title = st.text_input("Title (optional)", value="My Reading")
        pasted = st.text_area("Paste chapter or article text", height=160)
        if st.button("Build Concept Map", type="primary", use_container_width=True):
            if not api_key:
                st.error("Enter a Gemini API key above, or try Sample Demo.")
            else:
                with st.spinner("Building verified prerequisite DAG..."):
                    try:
                        doc = ingest_pasted_text(pasted, pasted_title)
                        ext, cycles = extract_concept_graph(doc.full_text, api_key, model_name)
                        _reset_map(ext, doc.full_text, cycles)
                        st.rerun()
                    except Exception as exc:
                        st.error(_friendly_error(exc))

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
    ["1. Guided Reading Path", "2. Quick Calibration (Bayesian Quiz)", "3. Study Metrics & Export"]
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
    st.markdown("#### User-Study Session Logger (for CS221 Evaluation)")
    st.caption("Export anonymized summary numbers for your report—no uploaded document text is exported.")
    participant_id = st.text_input("Participant ID (anonymized)", value="P1")
    elapsed_sec = int(time.time() - (st.session_state.session_start or time.time()))
    mastered_count = sum(1 for p in marginals.values() if p >= MASTERY_THRESHOLD)

    row = {
        "participant_id": participant_id,
        "doc_title": ext.doc_title,
        "goal_mode": goal_mode,
        "budget_minutes": budget_minutes,
        "n_concepts": len(ext.nodes),
        "n_prereq_edges": len(ext.edges),
        "cycles_broken": st.session_state.cycles_broken,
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
    }
    st.json(row)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(row.keys()))
    writer.writeheader()
    writer.writerow(row)
    st.download_button(
        "Download Session Summary CSV",
        data=buf.getvalue(),
        file_name=f"conceptgps_{participant_id}.csv",
        mime="text/csv",
    )
