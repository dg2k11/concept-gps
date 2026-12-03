"""Comprehensive unit & oracle verification for ConceptGPS core modules."""

from __future__ import annotations

import json
import py_compile
import random
import re
from pathlib import Path

import networkx as nx

from cs221_engine import (
    MASTERY_THRESHOLD,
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
    SAMPLE_ARTICLE_TEXT,
    enforce_dag,
    load_demo_graph,
    verify_source_quotes,
)
from ingest import (
    canonical_youtube_url,
    extract_youtube_video_id,
    html_to_document,
    ingest_pdf_bytes,
    pick_source,
    timestamp_to_seconds,
)
from models import ConceptGraphExtraction, ConceptNode, DiagnosticQuestion, PrereqEdge
from viz import build_study_notes_markdown, recommended_iframe_height, render_concept_dag_html


def brute_force_oracle(extraction, marginals, weights, budget):
    g = build_nx_dag(extraction)
    topo = list(nx.topological_sort(g))
    unmastered = [nid for nid in topo if marginals.get(nid, 0.5) < MASTERY_THRESHOLD]
    cands = unmastered if unmastered else topo
    cand_set = set(cands)
    node_map = {n.id: n for n in extraction.nodes}
    ancs = {nid: nx.ancestors(g, nid) & cand_set for nid in cands}

    best = 0.0
    n = len(cands)
    for mask in range(1 << n):
        chosen = {cands[i] for i in range(n) if (mask >> i) & 1}
        # Check prerequisite closure
        if any(not ancs[nid].issubset(chosen) for nid in chosen):
            continue
        t = sum(node_map[nid].read_minutes for nid in chosen)
        if t > budget:
            continue
        val = sum(weights[nid] * (1.0 - marginals[nid]) for nid in chosen)
        if val > best:
            best = val
    return round(best, 3)


def main() -> None:
    root = Path(__file__).parent
    for fname in (
        "models.py", "ingest.py", "graph_builder.py", "cs221_engine.py", "viz.py", "ui_theme.py", "study_store.py",
        "notes_export.py", "app.py",
    ):
        py_compile.compile(str(root / fname), doraise=True)
    print("[PASS] All 9 Python files compile cleanly.")

    # 1. Demo graph & quote grounding
    ext, text = load_demo_graph()
    assert len(ext.nodes) == 8
    assert all(n.quote_verified for n in ext.nodes), "Demo quotes should all verify"
    print("[PASS] Demo graph loaded with 8/8 verified verbatim source quotes.")

    # 2. Hallucinated quote rejection
    fake_ext = ext.model_copy(deep=True)
    fake_ext.nodes[0].source_quote = "Quantum elephants spontaneously leap over every budgeting spreadsheet."
    fake_ext = verify_source_quotes(fake_ext, text)
    assert not fake_ext.nodes[0].quote_verified
    print("[PASS] Hallucinated quote rejected deterministically.")

    # 3. Cycle breaking
    cyc_ext = ext.model_copy(deep=True)
    cyc_ext.edges.append(
        PrereqEdge(
            source="calibrated_execution",
            target="inside_vs_outside_view",
            reason="Artificial test cycle",
            confidence=0.20,
        )
    )
    fixed, removed = enforce_dag(cyc_ext)
    assert removed == 1
    assert nx.is_directed_acyclic_graph(build_nx_dag(fixed))
    print("[PASS] Cycle breaker removed weakest back-edge and restored DAG.")

    # 4. Exact Bayesian forward + backward diagnostic propagation
    ratings_low = {n.id: "Shaky" for n in ext.nodes}
    ratings_low["inside_vs_outside_view"] = "New to me"
    ratings_high = {n.id: "Shaky" for n in ext.nodes}
    ratings_high["inside_vs_outside_view"] = "Know it"

    m_low = compute_exact_marginals(ext, ratings_low, {})
    m_high = compute_exact_marginals(ext, ratings_high, {})
    assert m_low["base_rate_neglect"] < m_high["base_rate_neglect"] - 0.15
    assert m_low["planning_fallacy"] < m_high["planning_fallacy"] - 0.02
    # Also verify all-"Know it" turns the full chain green (>= 0.75)
    m_all_known = compute_exact_marginals(ext, {n.id: "Know it" for n in ext.nodes}, {})
    assert all(p >= MASTERY_THRESHOLD for p in m_all_known.values()), f"Expected all green, got {m_all_known}"
    print(
        f"[PASS] Forward Noisy-AND propagation verified "
        f"(base_rate_neglect: {m_low['base_rate_neglect']:.3f} vs {m_high['base_rate_neglect']:.3f}; "
        f"min all-known belief: {min(m_all_known.values()):.3f})."
    )

    m_base = compute_exact_marginals(ext, {n.id: "Shaky" for n in ext.nodes}, {})
    m_fail_pf = compute_exact_marginals(ext, {n.id: "Shaky" for n in ext.nodes}, {"q2": False})
    m_pass_pf = compute_exact_marginals(ext, {n.id: "Shaky" for n in ext.nodes}, {"q2": True})
    assert m_fail_pf["planning_fallacy"] < m_base["planning_fallacy"]
    assert m_fail_pf["base_rate_neglect"] < m_base["base_rate_neglect"]
    assert m_pass_pf["base_rate_neglect"] > m_base["base_rate_neglect"]
    print(
        f"[PASS] Backward Bayesian diagnostic propagation verified "
        f"(parent belief after failing vs passing child: "
        f"{m_fail_pf['base_rate_neglect']:.3f} < {m_base['base_rate_neglect']:.3f} < {m_pass_pf['base_rate_neglect']:.3f})."
    )

    # 4b. The "probably know" guess runs backward (you know X, so you know what X builds on), never forward
    shaky = {n.id: "Shaky" for n in ext.nodes}
    m_tap_basic = compute_exact_marginals(ext, {**shaky, "inside_vs_outside_view": "Know it"}, {})
    assert m_tap_basic["base_rate_neglect"] < MASTERY_THRESHOLD, "Knowing a basic idea should not mark a later idea as known"
    m_tap_later = compute_exact_marginals(ext, {**shaky, "planning_fallacy": "Know it"}, {})
    for basic in ("inside_vs_outside_view", "anchoring", "base_rate_neglect"):
        assert m_tap_later[basic] >= MASTERY_THRESHOLD, f"Knowing The Planning Fallacy should suggest {basic} is known"
    later_hits, prereq_hits, prereq_total, answer_hits, taps = _probably_known_sweep()
    assert later_hits == 0 and answer_hits == 0, "A tap or a right answer should never mark a later idea as known"
    assert prereq_hits / prereq_total >= 0.75, f"Too few basics inferred: {prereq_hits}/{prereq_total}"
    print(
        f"[PASS] Probably-known guesses run backward on 120 random maps: 0 of {taps:,} taps and 0 of {taps:,} right "
        f"answers marked a later idea as known; {100.0 * prereq_hits / prereq_total:.1f}% of direct prerequisites inferred."
    )

    # 5. Active Information Gain ranking
    w = goal_weights(ext, "Core thesis fast")
    recs = rank_diagnostic_questions(ext, {n.id: "Shaky" for n in ext.nodes}, {}, w)
    assert len(recs) == 6
    assert recs[0].expected_info_gain > 0.0
    print(f"[PASS] EIG active selector top pick: {recs[0].question.id} ({recs[0].expected_info_gain:.4f} bits).")

    # 6. Branch-and-Bound vs Brute-Force Oracle across 30 random DAGs
    rng = random.Random(221)
    for trial in range(30):
        n_nodes = rng.randint(6, 11)
        nodes = [
            ConceptNode(
                id=f"c{i}",
                title=f"Concept {i}",
                summary="Summary",
                example="Example",
                read_minutes=rng.randint(1, 5),
                importance=round(rng.uniform(0.2, 1.0), 2),
                source_location=f"Page {i+1}",
                source_quote="sample",
            )
            for i in range(n_nodes)
        ]
        edges = []
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if rng.random() < 0.30:
                    edges.append(PrereqEdge(source=f"c{i}", target=f"c{j}", reason="r", confidence=0.8))
        rand_ext = ConceptGraphExtraction(
            doc_title="T", doc_thesis="Th", nodes=nodes, edges=edges, questions=[]
        )
        m = {n.id: rng.uniform(0.05, 0.90) for n in nodes}
        rw = {n.id: rng.uniform(0.2, 2.0) for n in nodes}
        budget = rng.randint(4, 15)
        plan = plan_reading_path(rand_ext, m, rw, budget_minutes=budget)
        oracle = brute_force_oracle(rand_ext, m, rw, budget)
        assert abs(plan.expected_gain - oracle) <= 1e-2, f"Mismatch on trial {trial}: {plan.expected_gain} vs {oracle}"
        assert plan.prereq_violations == 0
        assert plan.total_minutes <= budget
    print("[PASS] Branch-and-Bound matched exact 2^N brute-force oracle on 30/30 random DAGs with 0 violations.")

    # 7. Interactive HTML visualization check (text + YouTube modes) & coverage_pct + goal isolation
    w_friendly = goal_weights(ext, "Get the big picture fast")
    assert w_friendly == w, "Friendly goal label should match legacy weights"
    plan_demo = plan_reading_path(ext, m_base, w_friendly, budget_minutes=10)
    plan_thorough = plan_reading_path(ext, m_base, goal_weights(ext, "Learn it thoroughly"), budget_minutes=19)
    plan_focus_anchor = plan_reading_path(
        ext, m_base, goal_weights(ext, "Focus on one specific idea", focus_node_id="anchoring"), budget_minutes=10
    )
    plan_focus_premortem = plan_reading_path(
        ext, m_base, goal_weights(ext, "Focus on one specific idea", focus_node_id="pre_mortem"), budget_minutes=14
    )
    assert len(plan_thorough.ordered_ids) == len(ext.nodes)
    assert plan_focus_anchor.ordered_ids == ["anchoring"], f"Expected isolated focus path, got {plan_focus_anchor.ordered_ids}"
    assert "pre_mortem" in plan_focus_premortem.ordered_ids and "reference_class_forecasting" not in plan_focus_premortem.ordered_ids
    assert plan_demo.ordered_ids != plan_thorough.ordered_ids
    assert 0 <= plan_demo.coverage_pct <= 100
    assert 0 <= plan_demo.linear_coverage_pct <= 100
    html_route = render_concept_dag_html(ext, m_base, plan_focus_premortem.ordered_ids, focus_node_id="pre_mortem")
    assert "<svg " in html_route and "#1</text>" in html_route and "Quoted from" in html_route
    assert "showEdge(" in html_route and "YOUR GOAL</text>" in html_route
    assert "Your route" in html_route and "Not in this route" in html_route and "Not needed for your goal" in html_route
    assert "% familiar" not in html_route and "% known" not in html_route, "Cards should not show raw percentages"
    assert "Top-to-Bottom View" in html_route and recommended_iframe_height(ext) >= 520

    # Done overlay, explicit vs. inferred known states. Knowing The Planning Fallacy suggests the
    # reader knows the basics it builds on, which show as "probably known".
    m_known_mix = compute_exact_marginals(
        ext, {**{n.id: "Shaky" for n in ext.nodes}, "planning_fallacy": "Know it"}, {}
    )
    inferred_ids = {
        nid for nid, p in m_known_mix.items() if p >= MASTERY_THRESHOLD and nid != "planning_fallacy"
    }
    assert inferred_ids, "Knowing a later idea should mark some of its basics as probably known"
    plan_mix = plan_reading_path(ext, m_known_mix, w_friendly, budget_minutes=10)
    html_mix = render_concept_dag_html(
        ext,
        m_known_mix,
        plan_mix.ordered_ids,
        done_ids={plan_mix.ordered_ids[0]},
        inferred_known_ids=inferred_ids,
    )
    assert "Known \u00b7 skipped" in html_mix and "Done \u00b7" in html_mix
    assert "Probably known \u00b7 skipped" in html_mix and "which builds on this" in html_mix
    notes_md = build_study_notes_markdown(
        ext, plan_demo.ordered_ids, "Get the big picture fast", plan_demo.total_minutes, done_ids={plan_demo.ordered_ids[0]}
    )
    assert "## Personalized Study Plan" in notes_md and "In practice:" in notes_md and "(done)" in notes_md
    html_yt = render_concept_dag_html(
        ext, m_base, plan_demo.ordered_ids, source_type="youtube", source_url="https://www.youtube.com/watch?v=aircAruvnKk"
    )
    assert "Said at" in html_yt and "const IS_VIDEO = true;" in html_yt
    app_src = (root / "app.py").read_text(encoding="utf-8")
    assert "Under the hood: CS221" not in app_src and "Expected Information Gain" not in app_src
    print(
        f"[PASS] Self-contained SVG DAG rendered ({len(html_route)} chars), "
        f"demo path={plan_demo.ordered_ids}, thorough={len(plan_thorough.ordered_ids)} steps, "
        f"focus(pre_mortem)={plan_focus_premortem.ordered_ids}, inferred known={sorted(inferred_ids)}."
    )

    # 7b. Goal helpers: suggested time, focus trail, and default focus target
    assert suggested_minutes(ext, m_base, "Get the big picture fast") == 10
    assert suggested_minutes(ext, m_base, "Learn it thoroughly") == sum(n.read_minutes for n in ext.nodes)
    chain_minutes, chain_ids = focus_chain(ext, m_base, "pre_mortem")
    assert chain_ids[-1] == "pre_mortem" and "reference_class_forecasting" not in chain_ids
    assert suggested_minutes(ext, m_base, "Focus on one specific idea", "pre_mortem") == chain_minutes
    assert default_focus_node(ext) in {n.id for n in ext.nodes}
    # Explicitly known idea stays known even after adding back an inferred child
    m_add_back = compute_exact_marginals(
        ext,
        {**{n.id: "Shaky" for n in ext.nodes}, "inside_vs_outside_view": "Know it", "base_rate_neglect": "New to me"},
        {},
    )
    assert m_add_back["base_rate_neglect"] < MASTERY_THRESHOLD
    # An empty route reads differently when everything is known vs. when the time is too short
    from ui_theme import route_summary_html

    assert "Nothing left to study" in route_summary_html(0, 0, 19, 8, "get the big picture", nothing_left=True)
    assert "No step fits yet" in route_summary_html(0, 0, 19, 8, "get the big picture", nothing_left=False)
    assert "3 steps" in route_summary_html(3, 9, 19, 8, "get the big picture")
    print(
        f"[PASS] Goal helpers verified (focus trail to pre_mortem = {chain_minutes} min; "
        f"added-back child belief {m_add_back['base_rate_neglect']:.3f}, parent {m_add_back['inside_vs_outside_view']:.3f})."
    )

    # 8. YouTube URL & timestamp helpers
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=aircAruvnKk&t=42s") == "aircAruvnKk"
    assert extract_youtube_video_id("https://youtu.be/aircAruvnKk?si=abc") == "aircAruvnKk"
    assert extract_youtube_video_id("https://m.youtube.com/shorts/aircAruvnKk") == "aircAruvnKk"
    assert extract_youtube_video_id("youtube.com/watch/?v=aircAruvnKk") == "aircAruvnKk"
    assert extract_youtube_video_id("https://www.youtube.com/live/aircAruvnKk") == "aircAruvnKk"
    assert extract_youtube_video_id("https://paulgraham.com/read.html") is None
    assert canonical_youtube_url("https://youtu.be/aircAruvnKk") == "https://www.youtube.com/watch?v=aircAruvnKk"
    assert timestamp_to_seconds("02:53") == 173
    assert timestamp_to_seconds("1:02:05") == 3725
    assert timestamp_to_seconds("Around 04:10 in lecture") == 250
    assert timestamp_to_seconds("Page 3") is None
    print("[PASS] YouTube URL detection and timestamp parsing verified cleanly.")

    # 9. Persistent study store round-trip in isolated temp SQLite file
    import tempfile
    import study_store

    orig_db = study_store.DB_PATH
    with tempfile.TemporaryDirectory() as tmpdir:
        study_store.DB_PATH = Path(tmpdir) / "test_study.db"
        rid, sinks = study_store.save_response(
            {
                "participant_id": "TestUser-1",
                "consent_given": True,
                "doc_title": ext.doc_title,
                "source_type": "demo",
                "baseline_usual_minutes": 18,
                "found_prereq_gap": "Yes",
                "helpfulness_rating": 5,
                "clarity_rating": 4,
                "what_worked_well": "Prerequisite chain was super clear.",
            },
            st_secrets=None,
        )
        assert rid == 1 and sinks["sqlite"] is True
        loaded = study_store.load_all_responses(include_remote=False)
        assert len(loaded) == 1 and loaded[0]["participant_id"] == "TestUser-1"
        csv_text = study_store.responses_to_csv(loaded)
        assert "TestUser-1" in csv_text and "Prerequisite chain" in csv_text
    study_store.DB_PATH = orig_db
    # With no backup settings the researcher is told plainly that backup is off
    import os

    saved_backup_env = {k: os.environ.pop(k, None) for k in ("STUDY_GIST_ID", "STUDY_GH_TOKEN")}
    try:
        status = study_store.backup_status(None)
        assert status["state"] == "off" and "STUDY_GH_TOKEN" in status["detail"], status
    finally:
        for k, v in saved_backup_env.items():
            if v is not None:
                os.environ[k] = v
    print("[PASS] Study storage SQLite save/load/CSV export verified cleanly; backup-off status reported.")

    # 9b. Downloadable notes as Word and PDF
    import io as _io
    import zipfile

    import fitz

    from notes_export import build_notes_docx, build_notes_pdf, gather_notes, notes_filename

    route = plan_demo.ordered_ids
    notes = gather_notes(
        ext, route, "Big picture", plan_demo.total_minutes, done_ids={route[0]}, source_label="Sample reading",
        known_ids=["groupthink"], later_ids=["pre_mortem"],
    )
    notes.steps[0].summary += " Unicode check: \u201cquotes\u201d \u2014 caf\u00e9 \u2192 \u2713."
    docx_bytes = build_notes_docx(notes)
    with zipfile.ZipFile(_io.BytesIO(docx_bytes)) as z:
        body = z.read("word/document.xml").decode("utf-8")
    first_title = load_demo_graph()[0].nodes[0].title
    assert docx_bytes[:2] == b"PK" and "In practice: " in body and "Left for later: " in body
    pdf_bytes = build_notes_pdf(notes)
    pdf_text = "".join(page.get_text() for page in fitz.open(stream=pdf_bytes, filetype="pdf"))
    step_titles = [n.title for n in ext.nodes if n.id in route]
    assert pdf_bytes[:5] == b"%PDF-" and all(t.split()[0] in pdf_text for t in step_titles)
    assert "Done \u2713" in pdf_text and "caf\u00e9" in pdf_text and "Skipped because you know them" in pdf_text
    video = gather_notes(
        ext, route[:2], "Learn it all", 5, source_label="YouTube video", source_type="youtube",
        source_url="https://www.youtube.com/watch?v=aircAruvnKk",
    )
    for step in video.steps:
        step.where, step.link = "Said around 02:43", "https://www.youtube.com/watch?v=aircAruvnKk&t=163s"
    video_pdf = fitz.open(stream=build_notes_pdf(video), filetype="pdf")
    assert any(link.get("uri", "").endswith("t=163s") for page in video_pdf for link in page.get_links())
    assert notes_filename(notes, "pdf").endswith("-study-notes.pdf") and first_title
    print(f"[PASS] Study notes export as Word ({len(docx_bytes) // 1024} KB) and PDF ({len(pdf_bytes) // 1024} KB), "
          "with Unicode text and clickable video moments.")

    # 10. Input routing and friendly ingest errors
    assert pick_source("notes.pdf", "https://example.com", "some text") == ("pdf", "notes.pdf")
    assert pick_source(None, "https://youtu.be/aircAruvnKk", "") == ("youtube", "https://www.youtube.com/watch?v=aircAruvnKk")
    assert pick_source(None, "paulgraham.com/read.html", "") == ("url", "paulgraham.com/read.html")
    assert pick_source(None, "", "word " * 80)[0] == "text"
    assert pick_source(None, "", "https://youtu.be/aircAruvnKk") == ("youtube", "https://www.youtube.com/watch?v=aircAruvnKk")
    assert pick_source(None, "two words", "")[0] is None
    assert pick_source(None, "localhost", "")[0] is None
    assert pick_source(None, "", "")[0] is None
    text_pdf = _make_pdf([SAMPLE_ARTICLE_TEXT[:900], SAMPLE_ARTICLE_TEXT[900:]])
    doc = ingest_pdf_bytes(text_pdf, "Why_Plans_Fail.pdf")
    assert doc.full_text.startswith("[Page 1]") and doc.title == "Why Plans Fail" and doc.word_count > 150
    for bad_bytes, expected in (
        (_make_image_only_pdf(), "no selectable text"),
        (_make_locked_pdf(), "password-protected"),
        (b"this is not a pdf", "couldn't open this PDF"),
    ):
        try:
            ingest_pdf_bytes(bad_bytes, "bad.pdf")
            raise AssertionError(f"Expected a friendly error containing {expected!r}")
        except ValueError as exc:
            assert expected in str(exc), str(exc)
    print("[PASS] Input routing (PDF > link > text) and friendly PDF errors verified (scanned, locked, corrupt).")

    # 10b. Web pages: modern <p> articles and older essays laid out with <br> both yield readable text
    essay_lines = "<br><br>".join(SAMPLE_ARTICLE_TEXT.replace("\n", " ").split(". "))
    old_style = f"<html><head><title>Old Essay</title></head><body><table><tr><td><font>{essay_lines}</font></td></tr></table></body></html>"
    modern = (
        "<html><head><title>Modern Post</title></head><body><nav>Home About Contact</nav><article>"
        + "".join(f"<p>{para}</p>" for para in SAMPLE_ARTICLE_TEXT.split("\n") if para.strip())
        + "</article><footer>Copyright</footer></body></html>"
    )
    old_doc, modern_doc = html_to_document(old_style), html_to_document(modern)
    assert old_doc.title == "Old Essay" and old_doc.word_count > 150 and "reference-class forecasting" in old_doc.full_text
    assert modern_doc.title == "Modern Post" and "Copyright" not in modern_doc.full_text and modern_doc.word_count > 150
    try:
        html_to_document("<html><body><p>Please sign in to continue.</p></body></html>")
        raise AssertionError("Expected a friendly error for pages with too little text")
    except ValueError as exc:
        assert "enough readable text" in str(exc)
    print(f"[PASS] Web page text extraction verified (essay without <p>: {old_doc.word_count} words, article: {modern_doc.word_count} words).")

    # 11. Full user journey in Streamlit's headless AppTest with the AI and network calls stubbed out
    run_app_journey(root, text_pdf)


def _probably_known_sweep(n_maps: int = 120, seed: int = 221) -> tuple[int, int, int, int, int]:
    """Taps (and separately answers right) every idea of random maps, one at a time.

    Returns (taps that marked a later idea as known, direct prerequisites marked as known,
    direct prerequisites in total, right answers that marked a later idea as known, taps).
    """
    rng = random.Random(seed)
    later_hits = prereq_hits = prereq_total = answer_hits = taps = 0
    for _ in range(n_maps):
        n = rng.randint(6, 11)
        nodes = [
            ConceptNode(
                id=f"c{i}", title=f"C{i}", summary="s", example="e", read_minutes=rng.randint(1, 5),
                importance=round(rng.uniform(0.2, 1.0), 2), source_location="p", source_quote="q",
            )
            for i in range(n)
        ]
        edges = [
            PrereqEdge(source=f"c{i}", target=f"c{j}", reason="r", confidence=0.8)
            for i in range(n)
            for j in range(i + 1, n)
            if rng.random() < 0.30
        ]
        questions = [
            DiagnosticQuestion(
                id=f"q{i}", concept_id=f"c{i}", question="?", options=list("abcd"), correct_index=0, explanation="x"
            )
            for i in range(n)
        ]
        rand_ext = ConceptGraphExtraction(doc_title="T", doc_thesis="t", nodes=nodes, edges=edges, questions=questions)
        g = build_nx_dag(rand_ext)
        shaky = {node.id: "Shaky" for node in nodes}
        for node in nodes:
            later = nx.descendants(g, node.id)
            parents = set(g.predecessors(node.id))
            m_tap = compute_exact_marginals(rand_ext, {**shaky, node.id: "Know it"}, {})
            guessed = {x for x, p in m_tap.items() if p >= MASTERY_THRESHOLD and x != node.id}
            later_hits += bool(guessed & later)
            prereq_hits += len(guessed & parents)
            prereq_total += len(parents)
            m_quiz = compute_exact_marginals(rand_ext, shaky, {f"q{node.id[1:]}": True})
            answer_hits += bool({x for x, p in m_quiz.items() if p >= MASTERY_THRESHOLD} & later)
            taps += 1
    return later_hits, prereq_hits, prereq_total, answer_hits, taps


def _make_pdf(pages: list[str]) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(54, 54, 558, 780), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _make_image_only_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(100, 100, 400, 300), color=(0.1, 0.2, 0.8), fill=(0.8, 0.85, 1.0))
    data = doc.tobytes()
    doc.close()
    return data


def _make_locked_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Secret notes about reference-class forecasting.")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader")
    doc.close()
    return data


def run_app_journey(root: Path, text_pdf: bytes) -> None:
    """Clicks through every part of the app like a real user, with Gemini and web requests stubbed."""
    import os
    import tempfile

    import requests
    from streamlit.testing.v1 import AppTest

    import graph_builder
    import ingest as ingest_mod
    import study_store

    calls: list[tuple[str, str]] = []

    def fake_extract(source_text, api_key, model_name=None):
        calls.append(("text", source_text))
        demo, _ = load_demo_graph()
        return demo, 0

    def fake_extract_youtube(url, api_key, model_name=None):
        calls.append(("youtube", url))
        demo, _ = load_demo_graph()
        for i, node in enumerate(demo.nodes):
            node.source_location = f"0{i}:15"
        return demo, 0

    def fake_ingest_url(url, timeout=15):
        calls.append(("url", url))
        if "blocked" in url:
            resp = requests.Response()
            resp.status_code = 403
            raise requests.exceptions.HTTPError("403 Client Error: Forbidden", response=resp)
        return ingest_mod.IngestedDocument(
            title="Web article",
            source_type="pdf" if url.endswith(".pdf") else "url",
            full_text=SAMPLE_ARTICLE_TEXT,
            word_count=len(SAMPLE_ARTICLE_TEXT.split()),
        )

    saved = (graph_builder.extract_concept_graph, graph_builder.extract_concept_graph_from_youtube, ingest_mod.ingest_url)
    saved_env = {k: os.environ.get(k) for k in ("GEMINI_API_KEY", "STUDY_GIST_ID", "STUDY_GH_TOKEN", "STUDY_WEBHOOK_URL")}
    saved_db = study_store.DB_PATH
    tmpdir = tempfile.TemporaryDirectory()
    graph_builder.extract_concept_graph = fake_extract
    graph_builder.extract_concept_graph_from_youtube = fake_extract_youtube
    ingest_mod.ingest_url = fake_ingest_url
    for k in saved_env:
        os.environ.pop(k, None)
    os.environ["GEMINI_API_KEY"] = "test-key-not-real"
    study_store.DB_PATH = Path(tmpdir.name) / "journey.db"

    def ok(at):
        assert not at.exception, at.exception
        return at

    def texts(elements):
        return " ".join(str(e.value) for e in elements)

    def build_button(at):
        return next(b for b in at.button if b.label == "Build my map")

    def nonce(at):
        return at.session_state["uploader_nonce"]

    def new_document(at):
        at.button(key="new_doc").click()
        ok(at.run())
        assert at.session_state["view"] == "landing"

    try:
        at = AppTest.from_file(str(root / "app.py"), default_timeout=120)
        ok(at.run())
        assert at.session_state["view"] == "landing"
        assert len(at.file_uploader) == 1 and build_button(at) is not None

        # Empty form: a clear hint instead of a link-only warning
        build_button(at).click()
        ok(at.run())
        assert "Add a PDF, paste a link, or paste some text first." in texts(at.warning)
        assert at.session_state["view"] == "landing" and not calls

        # The reported bug: upload a PDF, click Build my map, get a map from the PDF
        at.file_uploader(key=f"src_pdf_{nonce(at)}").set_value(("Why_Plans_Fail.pdf", text_pdf, "application/pdf"))
        build_button(at).click()
        ok(at.run())
        assert at.session_state["view"] == "workspace", texts(at.warning) + texts(at.error)
        assert at.session_state["source_type"] == "pdf" and at.session_state["pending_build"] is None
        assert calls[-1][0] == "text" and calls[-1][1].startswith("[Page 1]")

        # Web article link
        new_document(at)
        at.text_input(key=f"src_link_{nonce(at)}").input("https://example.com/essay")
        build_button(at).click()
        ok(at.run())
        assert at.session_state["source_type"] == "url" and at.session_state["source_url"] == "https://example.com/essay"
        assert "Web article" in texts(at.markdown) and "Open the original" in texts(at.markdown)

        # A link straight to a PDF is labeled as a PDF and keeps its link to the original
        new_document(at)
        at.text_input(key=f"src_link_{nonce(at)}").input("https://example.com/paper.pdf")
        build_button(at).click()
        ok(at.run())
        assert at.session_state["source_type"] == "pdf"
        assert at.session_state["source_url"] == "https://example.com/paper.pdf"
        assert "Open the original" in texts(at.markdown)

        # YouTube link (short form) lands on the canonical watch URL with timestamp links
        new_document(at)
        at.text_input(key=f"src_link_{nonce(at)}").input("https://youtu.be/aircAruvnKk")
        build_button(at).click()
        ok(at.run())
        assert at.session_state["source_type"] == "youtube"
        assert at.session_state["source_url"] == "https://www.youtube.com/watch?v=aircAruvnKk"
        assert "Watch at" in texts(at.markdown)

        # Pasted text, with the reader's own title shown on the map
        new_document(at)
        at.text_input(key=f"src_title_{nonce(at)}").input("My compound interest notes")
        at.text_area(key=f"src_text_{nonce(at)}").input(SAMPLE_ARTICLE_TEXT)
        build_button(at).click()
        ok(at.run())
        assert at.session_state["source_type"] == "text"
        assert at.session_state["extraction"].doc_title == "My compound interest notes"

        # PDF and link together: the PDF wins
        new_document(at)
        at.file_uploader(key=f"src_pdf_{nonce(at)}").set_value(("Why_Plans_Fail.pdf", text_pdf, "application/pdf"))
        at.text_input(key=f"src_link_{nonce(at)}").input("https://example.com/other")
        build_button(at).click()
        ok(at.run())
        assert at.session_state["source_type"] == "pdf"

        # Friendly failures keep the reader on the landing page with a clear next step
        new_document(at)
        at.file_uploader(key=f"src_pdf_{nonce(at)}").set_value(("scan.pdf", _make_image_only_pdf(), "application/pdf"))
        build_button(at).click()
        ok(at.run())
        assert at.session_state["view"] == "landing" and at.session_state["pending_build"] is None
        assert "no selectable text" in texts(at.error)
        at.file_uploader(key=f"src_pdf_{nonce(at)}").set_value(None)
        at.text_input(key=f"src_link_{nonce(at)}").input("https://blocked.example.com/page")
        build_button(at).click()
        ok(at.run())
        assert "doesn't let apps read its pages" in texts(at.error)
        at.text_input(key=f"src_link_{nonce(at)}").input("not a link")
        build_button(at).click()
        ok(at.run())
        assert "doesn't look like a link" in texts(at.warning)

        # An interrupted build resumes from this session's cache without calling the AI again
        calls_before = len(calls)
        pdf_req = {"kind": "pdf", "value": "Why_Plans_Fail.pdf", "pdf_name": "Why_Plans_Fail.pdf", "pdf_bytes": text_pdf, "title": ""}
        at.session_state["pending_build"] = pdf_req
        ok(at.run())
        assert at.session_state["view"] == "workspace" and len(calls) == calls_before

        # Back and forth between the landing page and the current map
        new_document(at)
        at.button(key="back_to_map").click()
        ok(at.run())
        assert at.session_state["view"] == "workspace"

        # Sample reading and the full study workspace
        new_document(at)
        at.button(key="try_sample").click()
        ok(at.run())
        assert at.session_state["source_type"] == "demo" and at.slider(key="budget_minutes").value == 10
        total = sum(n.read_minutes for n in load_demo_graph()[0].nodes)

        at.session_state["goal_key"] = "all"
        ok(at.run())
        assert at.slider(key="budget_minutes").value == total
        at.slider(key="budget_minutes").set_value(8)
        ok(at.run())
        at.button(key="use_rec_minutes").click()
        ok(at.run())
        assert at.slider(key="budget_minutes").value == total

        at.session_state["goal_key"] = "focus"
        ok(at.run())
        focus_key = f"focus_target_{at.session_state['doc_seq']}"
        assert at.selectbox(key=focus_key).value == "pre_mortem"
        at.slider(key="budget_minutes").set_value(4)
        ok(at.run())
        at.button(key="use_focus_minutes").click()
        ok(at.run())
        assert at.slider(key="budget_minutes").value == 14
        at.selectbox(key=focus_key).set_value("anchoring")
        ok(at.run())
        assert at.slider(key="budget_minutes").value == 4

        # Tap-to-skip, the "probably know" inference, Keep, and Clear
        at.session_state["goal_key"] = "big"
        ok(at.run())
        known_key = f"known_pills_{at.session_state['doc_seq']}"
        # Knowing a basic idea never marks the ideas built on it as known
        at.session_state[known_key] = ["inside_vs_outside_view"]
        ok(at.run())
        assert "probably know" not in texts(at.markdown), "A basic idea alone should not mark later ideas as known"
        # Knowing a later idea suggests the reader knows the basics it builds on
        at.session_state[known_key] = ["planning_fallacy"]
        ok(at.run())
        assert "you probably know the ideas it builds on" in texts(at.markdown)
        route_keys = {b.key for b in at.button if b.key and b.key.startswith("btn_done_")}
        assert route_keys, "Route should still have steps"
        assert "btn_done_planning_fallacy" not in route_keys, "A known idea should leave the route"
        assert "btn_done_base_rate_neglect" not in route_keys, "A probably-known basic should leave the route"
        at.button(key="addback_base_rate_neglect").click()
        ok(at.run())
        assert at.session_state["self_ratings"]["base_rate_neglect"] == "New to me"
        assert at.session_state["self_ratings"]["planning_fallacy"] == "Know it"
        assert "btn_done_base_rate_neglect" in {b.key for b in at.button if b.key}, "Keep should put it back"
        # A round trip to the landing page keeps the plan: goal, time, and ideas marked as known
        budget_before = at.slider(key="budget_minutes").value
        new_document(at)
        at.button(key="back_to_map").click()
        ok(at.run())
        assert at.session_state[known_key] == ["planning_fallacy"], at.session_state[known_key]
        assert at.session_state["goal_key"] == "big" and at.slider(key="budget_minutes").value == budget_before
        assert at.session_state["self_ratings"]["planning_fallacy"] == "Know it"
        at.button(key="clear_known").click()
        ok(at.run())
        assert at.session_state[known_key] == [] and at.session_state["added_back_ids"] == []

        # Quick check: a right answer, then a wrong answer on an idea marked as known puts it back
        radio = next(r for r in at.radio if r.key and r.key.startswith("choice_"))
        qid = radio.key.split("_", 1)[1]
        question = next(q for q in load_demo_graph()[0].questions if q.id == qid)
        radio.set_value(question.options[question.correct_index])
        ok(at.run())
        at.button(key=f"check_{qid}").click()
        ok(at.run())
        assert at.session_state["quiz_answers"][qid] is True and "Correct." in texts(at.success)
        # A right answer skips that one idea, and only that idea
        assert "so your route skips it" in texts(at.success)
        assert f"btn_done_{question.concept_id}" not in {b.key for b in at.button if b.key}
        assert "probably know" not in texts(at.markdown), "A right answer should not mark the ideas built on it as known"
        # Mark every idea as known, so whatever question comes next is about a "known" idea
        at.session_state[known_key] = [n.id for n in load_demo_graph()[0].nodes]
        ok(at.run())
        # Knowing everything gives an empty route, never a list of ideas the reader just marked as known
        assert "Nothing left to study" in texts(at.markdown)
        assert not [b for b in at.button if b.key and b.key.startswith("btn_done_")]
        radio = next(r for r in at.radio if r.key and r.key.startswith("choice_"))
        qid = radio.key.split("_", 1)[1]
        question = next(q for q in load_demo_graph()[0].questions if q.id == qid)
        assert question.concept_id in at.session_state[known_key]
        radio.set_value(question.options[(question.correct_index + 1) % 4])
        ok(at.run())
        at.button(key=f"check_{qid}").click()
        ok(at.run())
        assert at.session_state["gaps_caught"] == 1 and question.concept_id not in at.session_state[known_key]
        assert "back in your route" in texts(at.info)
        at.button(key="reset_quiz").click()
        ok(at.run())
        assert at.session_state["quiz_answers"] == {}
        at.button(key="clear_known").click()
        ok(at.run())
        assert at.session_state[known_key] == []

        # Study step by step: done, undo, already knew, finish, keep going
        done_keys = [b.key for b in at.button if b.key and b.key.startswith("btn_done_")]
        assert done_keys, "Route should have steps to study"
        first = done_keys[0].removeprefix("btn_done_")
        at.button(key=f"btn_done_{first}").click()
        ok(at.run())
        assert first in at.session_state["done_ids"]
        at.button(key=f"btn_undo_{first}").click()
        ok(at.run())
        assert first not in at.session_state["done_ids"]
        at.button(key=f"btn_known_{first}").click()
        ok(at.run())
        assert first in at.session_state[known_key]
        for _ in range(12):
            remaining = [b.key for b in at.button if b.key and b.key.startswith("btn_done_")]
            if not remaining:
                break
            at.button(key=remaining[0]).click()
            ok(at.run())
        assert "Route complete" in texts(at.markdown)
        at.button(key="keep_going").click()
        ok(at.run())
        assert at.session_state["goal_key"] == "all"

        # Feedback form: consent is required, then the response is saved
        submit = next(b for b in at.button if b.label == "Submit feedback")
        submit.click()
        ok(at.run())
        assert "Please check the voluntary consent box" in texts(at.error)
        next(c for c in at.checkbox if c.label.startswith("Voluntary consent")).check()
        next(b for b in at.button if b.label == "Submit feedback").click()
        ok(at.run())
        assert "Thank you" in texts(at.success)
        saved_rows = study_store.load_all_responses(include_remote=False)
        assert len(saved_rows) == 1 and saved_rows[0]["source_type"] == "demo"
    finally:
        graph_builder.extract_concept_graph, graph_builder.extract_concept_graph_from_youtube, ingest_mod.ingest_url = saved
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        study_store.DB_PATH = saved_db
        tmpdir.cleanup()
    print(
        "[PASS] Full journey verified: empty form hint, PDF upload + Build, article link, PDF link, YouTube link, "
        "pasted text with own title, PDF beats link, scanned PDF, blocked site, bad link, resume after interruption, "
        "back to map, sample, goal and time hints, focus target, skip + backward probably-know + keep + clear, plan kept "
        "after a trip to the landing page, empty route when everything is known, quick check (a right answer skips only "
        "that idea) with gap caught, "
        "done/undo/already knew/finish/keep going, feedback consent and save."
    )


if __name__ == "__main__":
    main()
