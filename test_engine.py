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
from ingest import canonical_youtube_url, extract_youtube_video_id, timestamp_to_seconds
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
        "models.py", "ingest.py", "graph_builder.py", "cs221_engine.py", "viz.py", "ui_theme.py", "study_store.py", "app.py"
    ):
        py_compile.compile(str(root / fname), doraise=True)
    print("[PASS] All 8 Python files compile cleanly.")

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

    # Done overlay, explicit vs. inferred known states
    m_known_mix = compute_exact_marginals(
        ext, {**{n.id: "Shaky" for n in ext.nodes}, "inside_vs_outside_view": "Know it"}, {}
    )
    inferred_ids = {
        nid for nid, p in m_known_mix.items() if p >= MASTERY_THRESHOLD and nid != "inside_vs_outside_view"
    }
    plan_mix = plan_reading_path(ext, m_known_mix, w_friendly, budget_minutes=10)
    html_mix = render_concept_dag_html(
        ext,
        m_known_mix,
        plan_mix.ordered_ids,
        done_ids={plan_mix.ordered_ids[0]},
        inferred_known_ids=inferred_ids,
    )
    assert "Known \u00b7 skipped" in html_mix and "Done \u00b7" in html_mix
    if inferred_ids:
        assert "Probably known \u00b7 skipped" in html_mix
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
    print("[PASS] Study storage SQLite save/load/CSV export verified cleanly.")

    # 10. End-to-end app flow in Streamlit's headless AppTest (landing -> sample -> goals -> study -> new doc)
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(root / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["view"] == "landing"
    assert any("sample" in b.label.lower() for b in at.button), "Landing page should offer the sample reading"
    at.button(key="try_sample").click().run()
    assert not at.exception, at.exception
    assert at.session_state["view"] == "workspace"
    assert at.slider(key="budget_minutes").value == 10
    at.session_state["goal_key"] = "all"
    at.run()
    assert not at.exception, at.exception
    assert at.slider(key="budget_minutes").value == sum(n.read_minutes for n in ext.nodes)
    at.button(key="btn_done_inside_vs_outside_view").click().run()
    assert not at.exception, at.exception
    assert "inside_vs_outside_view" in at.session_state["done_ids"]
    known_key = f"known_pills_{at.session_state['doc_seq']}"
    at.session_state[known_key] = ["anchoring"]
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["self_ratings"]["anchoring"] == "Know it"
    at.session_state["goal_key"] = "focus"
    at.run()
    assert not at.exception, at.exception
    at.button(key="new_doc").click().run()
    assert not at.exception, at.exception
    assert at.session_state["view"] == "landing"
    print("[PASS] End-to-end app flow verified: landing, sample, goal switch, mark done, skip known, focus, new document.")


if __name__ == "__main__":
    main()
