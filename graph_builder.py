"""LLM concept-graph extraction, deterministic source grounding, cycle breaking, and Demo Mode."""

from __future__ import annotations

import re

import networkx as nx

from models import ConceptGraphExtraction, ConceptNode, DiagnosticQuestion, PrereqEdge

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

EXTRACTION_PROMPT = """You are building a structured Prerequisite Concept Map for a reader.
Read the source text below and return valid JSON matching the schema.

Rules:
1. Extract 8 to 11 atomic, distinct concepts that capture the author's real mental model.
2. Add directed prerequisite edges (source -> target) ONLY when understanding `source`
   genuinely helps the reader understand `target`. Keep the graph strictly acyclic (a DAG).
3. For EVERY concept, copy a verbatim 10-to-28-word `source_quote` directly from the text
   and note its `source_location` (e.g., 'Page 2' or the nearest section header). Never invent quotes.
4. Estimate realistic `read_minutes` (1 to 6 minutes per concept) and `importance` (0.2 to 1.0).
5. Write 6 to 8 sharp conceptual multiple-choice `DiagnosticQuestion` items (4 options each),
   prioritizing concepts that unlock downstream ideas or test cause-and-effect understanding.

SOURCE TEXT:
{source_text}
"""


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def verify_source_quotes(
    extraction: ConceptGraphExtraction, source_text: str
) -> ConceptGraphExtraction:
    """Deterministically verifies whether each node's source_quote appears in source_text."""
    norm_source = _normalize(source_text)
    source_tokens = norm_source.split()

    for node in extraction.nodes:
        norm_quote = _normalize(node.source_quote)
        if not norm_quote:
            node.quote_verified = False
            node.quote_match_score = 0.0
            continue

        if norm_quote in norm_source:
            node.quote_verified = True
            node.quote_match_score = 1.0
            continue

        # Sliding-window token recall fallback (handles PDF line-wrap hyphenation)
        q_tokens = norm_quote.split()
        q_set = set(q_tokens)
        win = max(len(q_tokens) + 6, 12)
        best_recall = 0.0
        # Fast sliding-window recall check (scales smoothly even on 120k-word full books)
        step = max(4, len(q_tokens) // 2)
        for start in range(0, max(1, len(source_tokens) - win + 1), step):
            chunk = set(source_tokens[start : start + win])
            recall = len(q_set & chunk) / max(len(q_set), 1)
            if recall > best_recall:
                best_recall = recall
                if best_recall >= 0.95:
                    break
        node.quote_match_score = round(best_recall, 2)
        node.quote_verified = best_recall >= 0.80

    return extraction


def enforce_dag(extraction: ConceptGraphExtraction) -> tuple[ConceptGraphExtraction, int]:
    """Removes invalid edges and breaks any cycles by dropping the lowest-confidence edge."""
    valid_ids = {n.id for n in extraction.nodes}
    seen_pairs: set[tuple[str, str]] = set()
    clean_edges: list[PrereqEdge] = []
    for e in extraction.edges:
        if e.source in valid_ids and e.target in valid_ids and e.source != e.target:
            if (e.source, e.target) not in seen_pairs:
                seen_pairs.add((e.source, e.target))
                clean_edges.append(e)

    g = nx.DiGraph()
    for n in extraction.nodes:
        g.add_node(n.id)
    for e in clean_edges:
        g.add_edge(e.source, e.target, confidence=e.confidence)

    removed = 0
    while not nx.is_directed_acyclic_graph(g):
        cycle = next(nx.simple_cycles(g))
        cycle_edges = [
            (cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))
        ]
        weakest = min(cycle_edges, key=lambda uv: g[uv[0]][uv[1]]["confidence"])
        g.remove_edge(*weakest)
        removed += 1

    kept_pairs = set(g.edges())
    extraction.edges = [e for e in clean_edges if (e.source, e.target) in kept_pairs]
    # Keep only valid 4-option questions pointing to real concepts
    extraction.questions = [
        q for q in extraction.questions if q.concept_id in valid_ids and len(q.options) == 4
    ]
    return extraction, removed


YOUTUBE_EXTRACTION_PROMPT = """You are building a structured Prerequisite Concept Map for someone learning from this YouTube video.
Watch and listen to the video and return valid JSON matching the schema.

Rules:
1. Extract 8 to 11 atomic, distinct concepts that capture the speaker's core mental model.
2. Add directed prerequisite edges (source -> target) ONLY when understanding `source`
   genuinely helps the viewer understand `target`. Keep the graph strictly acyclic (a DAG).
3. For EVERY concept, set `source_location` to the exact timestamp in the video where it is
   explained (formatted like '02:45' or '1:04:12'), and put a verbatim 10-to-25-word spoken quote
   from that moment into `source_quote`.
4. Estimate realistic `read_minutes` (1 to 6 minutes to review/absorb the concept) and `importance` (0.2 to 1.0).
5. Write 6 to 8 clear conceptual multiple-choice `DiagnosticQuestion` items (4 options each) testing
   understanding and cause-and-effect links across the video.
"""


def extract_concept_graph_from_youtube(
    youtube_url: str,
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> tuple[ConceptGraphExtraction, int]:
    """Uses Gemini native YouTube video understanding to extract a timestamped concept DAG."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    cfg_kwargs: dict = {
        "response_mime_type": "application/json",
        "response_schema": ConceptGraphExtraction,
        "temperature": 0.2,
    }
    if model_name == "gemini-2.5-flash":
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    elif model_name == "gemini-3.8-flash":
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")

    response = client.models.generate_content(
        model=model_name,
        contents=types.Content(
            parts=[
                types.Part(file_data=types.FileData(file_uri=youtube_url)),
                types.Part(text=YOUTUBE_EXTRACTION_PROMPT),
            ]
        ),
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    extraction = ConceptGraphExtraction.model_validate_json(response.text)
    ts_pat = re.compile(r"(?:\d{1,2}:)?\d{1,2}:\d{2}")
    for node in extraction.nodes:
        has_ts = bool(ts_pat.search(node.source_location or ""))
        has_quote = len((node.source_quote or "").split()) >= 5
        node.quote_verified = has_ts and has_quote
        node.quote_match_score = 1.0 if node.quote_verified else 0.5
    extraction, cycles_broken = enforce_dag(extraction)
    return extraction, cycles_broken


def extract_concept_graph(
    source_text: str,
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> tuple[ConceptGraphExtraction, int]:
    """Calls Gemini structured output, verifies source quotes, and guarantees a clean DAG."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    cfg_kwargs: dict = {
        "response_mime_type": "application/json",
        "response_schema": ConceptGraphExtraction,
        "temperature": 0.2,
    }
    if model_name == "gemini-2.5-flash":
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    elif model_name == "gemini-3.8-flash":
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")

    response = client.models.generate_content(
        model=model_name,
        contents=EXTRACTION_PROMPT.format(source_text=source_text),
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    extraction = ConceptGraphExtraction.model_validate_json(response.text)
    extraction = verify_source_quotes(extraction, source_text)
    extraction, cycles_broken = enforce_dag(extraction)
    return extraction, cycles_broken


# ---------------------------------------------------------------------------
# Built-in Sample Article (lets anyone test ConceptGPS without an API key)
# ---------------------------------------------------------------------------

SAMPLE_ARTICLE_TEXT = """[Section 1: Why Plans Miss Reality]
Most project plans fail not because teams lack skill, but because planners evaluate their project from the inside view. The inside view focuses on the unique details of the current plan and assumes every step will unfold smoothly. In contrast, the outside view starts by asking how long similar past projects actually took. Ignoring the outside view produces base-rate neglect, where a team discounts historical completion rates in favor of an optimistic story.

[Section 2: Anchoring and Optimism Bias]
Once a leader proposes an aggressive launch date, anchoring pulls every later estimate toward that first number even when engineers know it is arbitrary. Combined with base-rate neglect, anchoring feeds the planning fallacy: the systematic tendency to underestimate time, cost, and risk while overestimating benefits.

[Section 3: Fixing Decisions Before They Fail]
Two practical techniques counter the planning fallacy. First, reference-class forecasting forces a team to gather outcomes from ten comparable past projects and start their schedule from the historical median rather than a fresh guess. Second, a pre-mortem asks the group to imagine it is one year later and the project has failed completely, then work backward to list the most plausible causes. Because a pre-mortem legitimizes dissent, it breaks groupthink and surfaces hidden operational risks early. Together, reference-class forecasting and pre-mortems turn fragile optimistic schedules into calibrated execution plans.
"""


def load_demo_graph() -> tuple[ConceptGraphExtraction, str]:
    """Returns a grounded 8-node sample concept map for instant no-key exploration."""
    extraction = ConceptGraphExtraction(
        doc_title="Why Good Plans Fail: Decision Traps & Pre-Mortems",
        doc_thesis=(
            "Optimistic plans stem from relying on the inside view and arbitrary anchors; "
            "reference-class forecasting and pre-mortems replace fragile guesses with calibrated schedules."
        ),
        nodes=[
            ConceptNode(
                id="inside_vs_outside_view",
                title="Inside vs. Outside View",
                summary="The inside view looks only at unique details of the current plan, whereas the outside view anchors on historical outcomes from similar past projects.",
                example="Estimating a migration from scratch instead of checking how long the last five migrations took.",
                read_minutes=2,
                importance=0.90,
                source_location="Section 1",
                source_quote="The inside view focuses on the unique details of the current plan and assumes every step will unfold smoothly.",
            ),
            ConceptNode(
                id="base_rate_neglect",
                title="Base-Rate Neglect",
                summary="Discounting historical completion statistics because the current effort feels special or better staffed.",
                example="Ignoring that 70% of similar launches slipped by two months because this team feels more focused.",
                read_minutes=2,
                importance=0.85,
                source_location="Section 1",
                source_quote="Ignoring the outside view produces base-rate neglect, where a team discounts historical completion rates in favor of an optimistic story.",
            ),
            ConceptNode(
                id="anchoring",
                title="Schedule Anchoring",
                summary="An early arbitrary target date silently pulls all subsequent engineering and budget estimates toward that initial number.",
                example="A VP mentions a Q2 date in kickoff, and later estimates cluster tightly around Q2 despite open risks.",
                read_minutes=2,
                importance=0.80,
                source_location="Section 2",
                source_quote="Once a leader proposes an aggressive launch date, anchoring pulls every later estimate toward that first number even when engineers know it is arbitrary.",
            ),
            ConceptNode(
                id="planning_fallacy",
                title="The Planning Fallacy",
                summary="The predictable bias toward underestimating time, cost, and risk while overestimating upside when inside-view stories meet arbitrary anchors.",
                example="Budgeting six weeks for a rollout that comparable teams consistently needed four months to finish.",
                read_minutes=3,
                importance=0.95,
                source_location="Section 2",
                source_quote="Combined with base-rate neglect, anchoring feeds the planning fallacy: the systematic tendency to underestimate time, cost, and risk while overestimating benefits.",
            ),
            ConceptNode(
                id="reference_class_forecasting",
                title="Reference-Class Forecasting",
                summary="Grounding a new schedule in the empirical median of comparable past projects before adjusting for unique details.",
                example="Collecting durations from ten prior launches and starting the new timeline at their historical median.",
                read_minutes=3,
                importance=0.90,
                source_location="Section 3",
                source_quote="reference-class forecasting forces a team to gather outcomes from ten comparable past projects and start their schedule from the historical median rather than a fresh guess.",
            ),
            ConceptNode(
                id="groupthink",
                title="Silent Groupthink",
                summary="Social pressure to sound supportive makes teammates withhold doubts about shaky timelines or hidden failure points.",
                example="Engineers nod along in a kickoff review rather than sounding negative about an aggressive launch date.",
                read_minutes=2,
                importance=0.70,
                source_location="Section 3",
                source_quote="Because a pre-mortem legitimizes dissent, it breaks groupthink and surfaces hidden operational risks early.",
            ),
            ConceptNode(
                id="pre_mortem",
                title="The Pre-Mortem",
                summary="Assuming the project already failed a year from now and working backward to list concrete causes before committing resources.",
                example="Running a 30-minute workshop asking each owner why the rollout broke in production.",
                read_minutes=3,
                importance=0.95,
                source_location="Section 3",
                source_quote="a pre-mortem asks the group to imagine it is one year later and the project has failed completely, then work backward to list the most plausible causes.",
            ),
            ConceptNode(
                id="calibrated_execution",
                title="Calibrated Execution Plans",
                summary="Combining historical medians with pre-mortem risk lists yields realistic schedules with explicit buffers for real failure modes.",
                example="Pairing a median-based delivery window with concrete mitigations for the top three pre-mortem risks.",
                read_minutes=2,
                importance=0.85,
                source_location="Section 3",
                source_quote="Together, reference-class forecasting and pre-mortems turn fragile optimistic schedules into calibrated execution plans.",
            ),
        ],
        edges=[
            PrereqEdge(source="inside_vs_outside_view", target="base_rate_neglect", reason="Neglecting base rates happens when the inside view crowds out the outside view.", confidence=0.95),
            PrereqEdge(source="base_rate_neglect", target="planning_fallacy", reason="Ignoring past completion statistics is a primary driver of the planning fallacy.", confidence=0.95),
            PrereqEdge(source="anchoring", target="planning_fallacy", reason="Arbitrary early targets reinforce underestimates in the planning fallacy.", confidence=0.90),
            PrereqEdge(source="planning_fallacy", target="reference_class_forecasting", reason="Reference-class forecasting directly corrects planning-fallacy estimates.", confidence=0.92),
            PrereqEdge(source="inside_vs_outside_view", target="reference_class_forecasting", reason="Reference classes operationalize the outside view.", confidence=0.90),
            PrereqEdge(source="groupthink", target="pre_mortem", reason="Pre-mortems are designed to overcome groupthink by making dissent safe.", confidence=0.88),
            PrereqEdge(source="planning_fallacy", target="pre_mortem", reason="Pre-mortems expose risks masked by overly optimistic planning.", confidence=0.85),
            PrereqEdge(source="reference_class_forecasting", target="calibrated_execution", reason="Historical medians set realistic baseline timelines.", confidence=0.92),
            PrereqEdge(source="pre_mortem", target="calibrated_execution", reason="Pre-mortem failure causes supply concrete operational buffers.", confidence=0.92),
        ],
        questions=[
            DiagnosticQuestion(
                id="q1",
                concept_id="inside_vs_outside_view",
                question="What distinguishes the outside view from the inside view when estimating a project?",
                options=[
                    "Using outcomes from comparable past projects instead of only unique current details",
                    "Asking outside consultants to review the final budget spreadsheet",
                    "Breaking the project into smaller internal engineering subtasks",
                    "Adding a flat 10% buffer after asking each engineer for a best-case guess",
                ],
                correct_index=0,
                explanation="The outside view starts from historical base rates of similar past efforts rather than focusing solely on the current plan's specifics.",
            ),
            DiagnosticQuestion(
                id="q2",
                concept_id="planning_fallacy",
                question="According to the passage, which two mechanisms combine to produce the planning fallacy?",
                options=[
                    "Base-rate neglect and anchoring on an early arbitrary target",
                    "Reference-class forecasting and silent groupthink",
                    "Lack of engineering talent and frequent scope changes",
                    "Pre-mortems and overly conservative historical medians",
                ],
                correct_index=0,
                explanation="Base-rate neglect ignores historical odds while anchoring pulls estimates toward an arbitrary initial date.",
            ),
            DiagnosticQuestion(
                id="q3",
                concept_id="reference_class_forecasting",
                question="How does reference-class forecasting set an initial project timeline?",
                options=[
                    "Start from the historical median duration of comparable past projects",
                    "Average the most optimistic and most pessimistic team guesses",
                    "Use the shortest past project as a stretch goal",
                    "Simulate failure causes one year after launch",
                ],
                correct_index=0,
                explanation="Reference-class forecasting gathers comparable past outcomes and anchors the baseline schedule on their historical median.",
            ),
            DiagnosticQuestion(
                id="q4",
                concept_id="pre_mortem",
                question="Why is a pre-mortem more effective at surfacing hidden risks than simply asking 'any concerns?'",
                options=[
                    "Assuming failure already occurred legitimizes dissent and breaks groupthink",
                    "It replaces historical completion data with expert intuition",
                    "It removes the need to estimate project timelines",
                    "It scores each engineer individually after launch",
                ],
                correct_index=0,
                explanation="Framing failure as already having happened lowers social friction against voicing uncomfortable risks.",
            ),
            DiagnosticQuestion(
                id="q5",
                concept_id="anchoring",
                question="Why can an executive's casual 'let's aim for June' remark distort a schedule even if everyone knows June is arbitrary?",
                options=[
                    "Anchoring still pulls subsequent estimates toward the first stated number",
                    "It causes teams to rely too heavily on outside-view medians",
                    "It eliminates base-rate neglect during planning meetings",
                    "It forces engineers to run too many pre-mortems",
                ],
                correct_index=0,
                explanation="Anchoring operates even when people consciously know the initial number was arbitrary.",
            ),
            DiagnosticQuestion(
                id="q6",
                concept_id="calibrated_execution",
                question="What happens if a team runs a pre-mortem but skips reference-class forecasting?",
                options=[
                    "They may catch qualitative risks yet still start from an uncalibrated inside-view schedule",
                    "They automatically eliminate anchoring on early leadership deadlines",
                    "Their schedule becomes overly pessimistic compared to historical medians",
                    "They cannot identify any groupthink risks during kickoff",
                ],
                correct_index=0,
                explanation="Pre-mortems expose hidden failure causes, while reference-class forecasting calibrates the baseline timeline.",
            ),
        ],
    )
    extraction = verify_source_quotes(extraction, SAMPLE_ARTICLE_TEXT)
    extraction, _ = enforce_dag(extraction)
    return extraction, SAMPLE_ARTICLE_TEXT
