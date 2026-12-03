"""CS221 algorithmic core for ConceptGPS.

Implements three course-aligned algorithms on the extracted concept DAG:
1. Exact Bayesian Network inference (Noisy-AND prerequisite CPT + BKT slip/guess quiz
   observations), supporting both forward damping and backward diagnostic propagation.
2. Expected Information Gain (EIG) active question selection over the full concept DAG.
3. Exact Branch-and-Bound budgeted DAG reading-path planner enforcing prerequisite closure,
   benchmarked against linear and greedy-without-prerequisites baselines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

from models import ConceptGraphExtraction, ConceptNode, DiagnosticQuestion

# Generative Bayes Net parameters (Noisy-AND prerequisite model)
ROOT_PRIOR = 0.50          # Uninformative prior for root concepts before evidence
# Knowing an idea's basics makes it learnable, not known, so this stays well below the
# mastery threshold: knowing the prerequisites never marks a later idea as known by itself.
CHILD_ALL_PARENTS_OK = 0.60  # P(M_v = 1 | all prerequisites mastered)
# Without its basics an idea is rarely known, so knowing an idea is strong evidence that
# its prerequisites are known too (the backward "you probably know what it builds on" guess).
PREREQ_DAMPING = 0.05      # Multiplicative damping per missing prerequisite

# Noisy observation likelihoods for user self-ratings: (P(rating | M=1), P(rating | M=0))
RATING_LIKELIHOOD = {
    "New to me": (0.10, 0.85),
    "Shaky": (0.50, 0.50),     # Neutral observation (no directional shift)
    "Know it": (0.999, 0.001),  # A tap on an idea the reader already knows: near-certain evidence
}

# Standard BKT / MCQ observation noise parameters (4 choices)
QUIZ_SLIP = 0.08   # P(wrong | mastered)
QUIZ_GUESS = 0.25  # P(correct | unmastered)

# Threshold above which a concept is treated as mastered
MASTERY_THRESHOLD = 0.75


@dataclass
class QuestionRecommendation:
    question: DiagnosticQuestion
    expected_info_gain: float
    downstream_reach: int


@dataclass
class ReadingPlan:
    ordered_ids: list[str]
    total_minutes: int
    expected_gain: float
    prereq_violations: int
    linear_baseline_gain: float
    greedy_no_prereq_gain: float
    greedy_no_prereq_violations: int
    coverage_pct: int = 0
    linear_coverage_pct: int = 0


def build_nx_dag(extraction: ConceptGraphExtraction) -> nx.DiGraph:
    g = nx.DiGraph()
    for node in extraction.nodes:
        g.add_node(node.id, data=node)
    valid_ids = {n.id for n in extraction.nodes}
    for edge in extraction.edges:
        if edge.source in valid_ids and edge.target in valid_ids and edge.source != edge.target:
            g.add_edge(edge.source, edge.target, reason=edge.reason, confidence=edge.confidence)
    return g


def goal_weights(
    extraction: ConceptGraphExtraction,
    goal_mode: str = "Core thesis fast",
    focus_node_id: str | None = None,
) -> dict[str, float]:
    """Assigns per-concept utility weights tailored to the reader's selected goal."""
    g = build_nx_dag(extraction)
    weights = {}
    ancestors_of_focus: set[str] = set()
    if focus_node_id and focus_node_id in g:
        ancestors_of_focus = nx.ancestors(g, focus_node_id) | {focus_node_id}

    for node in extraction.nodes:
        out_reach = len(nx.descendants(g, node.id))
        if goal_mode in ("Core thesis fast", "Get the big picture fast"):
            # Favor highest-impact thesis concepts and central hubs
            w = (node.importance ** 1.6) * (1.0 + 0.18 * out_reach)
        elif goal_mode in ("Deep mastery", "Learn it thoroughly"):
            # Balance every topic evenly for comprehensive end-to-end mastery
            w = 0.70 + 0.30 * node.importance + 0.05 * out_reach
        elif goal_mode in ("Understand a specific concept", "Focus on one specific idea") and ancestors_of_focus:
            if node.id == focus_node_id:
                w = 3.0
            elif node.id in ancestors_of_focus:
                w = 1.6
            else:
                w = 0.0
        else:
            w = node.importance
        weights[node.id] = round(w, 4)
    return weights


def focus_chain(
    extraction: ConceptGraphExtraction,
    marginals: dict[str, float],
    focus_node_id: str | None,
) -> tuple[int, list[str]]:
    """Returns the minutes and ordered ids of the trail a reader needs to understand one idea."""
    if not focus_node_id:
        return 0, []
    g = build_nx_dag(extraction)
    if focus_node_id not in g:
        return 0, []
    node_map = {n.id: n for n in extraction.nodes}
    needed = nx.ancestors(g, focus_node_id) | {focus_node_id}
    topo = list(nx.topological_sort(g))
    trail = [nid for nid in topo if nid in needed and marginals.get(nid, 0.5) < MASTERY_THRESHOLD]
    if not trail:
        trail = [nid for nid in topo if nid in needed]
    return sum(node_map[nid].read_minutes for nid in trail), trail


def suggested_minutes(
    extraction: ConceptGraphExtraction,
    marginals: dict[str, float],
    goal_mode: str,
    focus_node_id: str | None = None,
) -> int:
    """Suggests a time budget that fits the reader's goal and what they already know."""
    unmastered = [n for n in extraction.nodes if marginals.get(n.id, 0.5) < MASTERY_THRESHOLD]
    pool = unmastered if unmastered else extraction.nodes
    total = sum(n.read_minutes for n in pool)
    if goal_mode in ("Deep mastery", "Learn it thoroughly"):
        return max(4, total)
    if goal_mode in ("Understand a specific concept", "Focus on one specific idea") and focus_node_id:
        chain_minutes, _ = focus_chain(extraction, marginals, focus_node_id)
        return max(4, chain_minutes)
    return max(6, min(14, int(round(total * 0.52))))


def default_focus_node(extraction: ConceptGraphExtraction) -> str | None:
    """Picks a substantive idea with real prerequisites as the default target for Focus mode."""
    if not extraction.nodes:
        return None
    g = build_nx_dag(extraction)
    topo = list(nx.topological_sort(g))
    if not topo:
        return extraction.nodes[0].id
    depths: dict[str, int] = {}
    for nid in topo:
        preds = list(g.predecessors(nid))
        depths[nid] = 0 if not preds else max(depths[p] + 1 for p in preds)
    max_depth = max(depths.values(), default=0)
    node_map = {n.id: n for n in extraction.nodes}
    ranked = sorted(
        topo,
        key=lambda nid: (
            1 <= depths[nid] < max_depth,
            depths[nid] >= 1,
            node_map[nid].importance,
            depths[nid],
        ),
        reverse=True,
    )
    return ranked[0]


def _binary_entropy(p: float) -> float:
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _joint_log_distribution(
    node_ids: list[str],
    parents_idx: list[list[int]],
    rating_likes: list[tuple[float, float]],
    observations: dict[int, list[bool]],
) -> np.ndarray:
    """Computes normalized exact joint posterior over all 2^N binary mastery states."""
    n = len(node_ids)
    n_states = 1 << n
    states = np.arange(n_states, dtype=np.uint32)
    bits = ((states[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.int8)

    log_prob = np.zeros(n_states, dtype=np.float64)
    for i in range(n):
        if parents_idx[i]:
            missing_parents = np.sum(1 - bits[:, parents_idx[i]], axis=1)
            p_one = np.clip(CHILD_ALL_PARENTS_OK * (PREREQ_DAMPING ** missing_parents), 0.01, 0.99)
        else:
            p_one = np.full(n_states, ROOT_PRIOR, dtype=np.float64)
        m_i = bits[:, i]
        log_prob += np.where(m_i == 1, np.log(p_one), np.log(1.0 - p_one))

        # Noisy self-rating observation factor P(R_i | M_i)
        r_like_1, r_like_0 = rating_likes[i]
        log_prob += np.where(m_i == 1, math.log(r_like_1), math.log(r_like_0))

        # Quiz observation factors P(O_q | M_i)
        for correct in observations.get(i, []):
            if correct:
                like = np.where(m_i == 1, 1.0 - QUIZ_SLIP, QUIZ_GUESS)
            else:
                like = np.where(m_i == 1, QUIZ_SLIP, 1.0 - QUIZ_GUESS)
            log_prob += np.log(like)

    log_prob -= np.max(log_prob)
    probs = np.exp(log_prob)
    probs /= np.sum(probs)
    return probs


def compute_exact_marginals(
    extraction: ConceptGraphExtraction,
    self_ratings: dict[str, str],
    quiz_answers: dict[str, bool],
) -> dict[str, float]:
    """Exact Bayesian Network inference returning P(M_i = 1 | evidence) for each concept.

    Uses exact enumeration over 2^N states for N <= 15 (takes <20ms with NumPy) and
    falls back to Markov-blanket Gibbs sampling if a graph exceeds 15 nodes.
    """
    g = build_nx_dag(extraction)
    node_ids = list(nx.topological_sort(g))
    idx_of = {nid: idx for idx, nid in enumerate(node_ids)}
    parents_idx = [[idx_of[p] for p in g.predecessors(nid)] for nid in node_ids]
    rating_likes = [RATING_LIKELIHOOD.get(self_ratings.get(nid, "Shaky"), (0.50, 0.50)) for nid in node_ids]

    q_by_id = {q.id: q for q in extraction.questions}
    obs_by_idx: dict[int, list[bool]] = {}
    for qid, is_correct in quiz_answers.items():
        if qid in q_by_id and q_by_id[qid].concept_id in idx_of:
            c_idx = idx_of[q_by_id[qid].concept_id]
            obs_by_idx.setdefault(c_idx, []).append(bool(is_correct))

    n = len(node_ids)
    if n == 0:
        return {}

    if n <= 15:
        probs = _joint_log_distribution(node_ids, parents_idx, rating_likes, obs_by_idx)
        states = np.arange(1 << n, dtype=np.uint32)
        marginals = {}
        for i, nid in enumerate(node_ids):
            mask = ((states >> i) & 1) == 1
            marginals[nid] = float(np.sum(probs[mask]))
        return marginals

    # Gibbs sampling fallback for larger graphs (N > 15)
    rng = np.random.default_rng(42)
    children_idx = [[idx_of[c] for c in g.successors(nid)] for nid in node_ids]
    state = (rng.random(n) < 0.5).astype(np.int8)
    counts = np.zeros(n, dtype=np.float64)
    burn_in, total_steps = 400, 2400

    for step in range(total_steps):
        for i in range(n):
            log_odds = [0.0, 0.0]
            r1, r0 = rating_likes[i]
            for val in (0, 1):
                state[i] = val
                if parents_idx[i]:
                    miss_i = sum(1 - state[p] for p in parents_idx[i])
                    p_i = min(max(CHILD_ALL_PARENTS_OK * (PREREQ_DAMPING ** miss_i), 0.01), 0.99)
                else:
                    p_i = ROOT_PRIOR
                lp = math.log(p_i if val == 1 else 1.0 - p_i)
                lp += math.log(r1 if val == 1 else r0)
                for correct in obs_by_idx.get(i, []):
                    like = (1.0 - QUIZ_SLIP if val == 1 else QUIZ_GUESS) if correct else (
                        QUIZ_SLIP if val == 1 else 1.0 - QUIZ_GUESS
                    )
                    lp += math.log(like)
                for ch in children_idx[i]:
                    miss_ch = sum(1 - state[p] for p in parents_idx[ch])
                    p_ch = min(max(CHILD_ALL_PARENTS_OK * (PREREQ_DAMPING ** miss_ch), 0.01), 0.99)
                    lp += math.log(p_ch if state[ch] == 1 else 1.0 - p_ch)
                log_odds[val] = lp
            m = max(log_odds)
            p1 = math.exp(log_odds[1] - m) / (math.exp(log_odds[0] - m) + math.exp(log_odds[1] - m))
            state[i] = 1 if rng.random() < p1 else 0
        if step >= burn_in:
            counts += state

    return {nid: float(counts[i] / (total_steps - burn_in)) for i, nid in enumerate(node_ids)}


def rank_diagnostic_questions(
    extraction: ConceptGraphExtraction,
    self_ratings: dict[str, str],
    quiz_answers: dict[str, bool],
    weights: dict[str, float],
) -> list[QuestionRecommendation]:
    """Ranks unanswered questions by exact Expected Information Gain across the concept DAG."""
    g = build_nx_dag(extraction)
    unanswered = [q for q in extraction.questions if q.id not in quiz_answers and q.concept_id in g]
    if not unanswered:
        return []

    current_m = compute_exact_marginals(extraction, self_ratings, quiz_answers)
    base_entropy = sum(weights.get(nid, 1.0) * _binary_entropy(p) for nid, p in current_m.items())

    recs: list[QuestionRecommendation] = []
    for q in unanswered:
        p_master = current_m[q.concept_id]
        p_correct = p_master * (1.0 - QUIZ_SLIP) + (1.0 - p_master) * QUIZ_GUESS

        m_if_right = compute_exact_marginals(extraction, self_ratings, {**quiz_answers, q.id: True})
        m_if_wrong = compute_exact_marginals(extraction, self_ratings, {**quiz_answers, q.id: False})

        h_right = sum(weights.get(nid, 1.0) * _binary_entropy(p) for nid, p in m_if_right.items())
        h_wrong = sum(weights.get(nid, 1.0) * _binary_entropy(p) for nid, p in m_if_wrong.items())

        expected_post_h = p_correct * h_right + (1.0 - p_correct) * h_wrong
        eig = max(0.0, base_entropy - expected_post_h)
        recs.append(
            QuestionRecommendation(
                question=q,
                expected_info_gain=round(eig, 4),
                downstream_reach=len(nx.descendants(g, q.concept_id)),
            )
        )

    recs.sort(key=lambda r: (r.expected_info_gain, r.downstream_reach), reverse=True)
    return recs


def _count_prereq_violations(
    ordered_ids: list[str], g: nx.DiGraph, marginals: dict[str, float]
) -> int:
    seen: set[str] = set()
    violations = 0
    for nid in ordered_ids:
        for parent in g.predecessors(nid):
            if marginals.get(parent, 0.5) < MASTERY_THRESHOLD and parent not in seen:
                violations += 1
        seen.add(nid)
    return violations


def plan_reading_path(
    extraction: ConceptGraphExtraction,
    marginals: dict[str, float],
    weights: dict[str, float],
    budget_minutes: int,
) -> ReadingPlan:
    """Finds the optimal prerequisite-closed reading path via Branch-and-Bound search.

    Maximizes sum_{i in S} weights[i] * (1 - P(M_i = 1)) subject to:
      1) sum_{i in S} read_minutes[i] <= budget_minutes
      2) For every v in S and parent u of v with P(M_u = 1) < MASTERY_THRESHOLD, u is in S
         and ordered before v.
    """
    g = build_nx_dag(extraction)
    node_map: dict[str, ConceptNode] = {n.id: n for n in extraction.nodes}
    topo = list(nx.topological_sort(g))

    # Candidate pool: relevant unmastered concepts (or all relevant positive-weight nodes if mastered)
    positive = [nid for nid in topo if weights.get(nid, 1.0) > 0.0]
    pool = positive if positive else topo
    unmastered = [nid for nid in pool if marginals.get(nid, 0.5) < MASTERY_THRESHOLD]
    candidates = unmastered if unmastered else pool

    idx_of = {nid: i for i, nid in enumerate(candidates)}
    n = len(candidates)
    times = [node_map[nid].read_minutes for nid in candidates]
    gains = [weights.get(nid, 1.0) * (1.0 - marginals.get(nid, 0.5)) for nid in candidates]

    # Required unmastered ancestors and descendants inside `candidates`
    req_ancestors: list[int] = []
    desc_masks: list[int] = []
    for nid in candidates:
        amask = 0
        for anc in nx.ancestors(g, nid):
            if anc in idx_of:
                amask |= 1 << idx_of[anc]
        req_ancestors.append(amask)

        dmask = 0
        for desc in nx.descendants(g, nid):
            if desc in idx_of:
                dmask |= 1 << idx_of[desc]
        desc_masks.append(dmask)

    # Order branching by gain/minute descending
    order = sorted(range(n), key=lambda i: gains[i] / max(times[i], 1), reverse=True)

    best_gain = -1.0
    best_mask = 0

    def fractional_upper_bound(chosen_mask: int, excluded_mask: int, rem_budget: int, cur_gain: float) -> float:
        ub = cur_gain
        rem = rem_budget
        blocked = chosen_mask | excluded_mask
        for i in order:
            if (blocked >> i) & 1:
                continue
            if times[i] <= rem:
                ub += gains[i]
                rem -= times[i]
            elif rem > 0:
                ub += gains[i] * (rem / times[i])
                break
        return ub

    def dfs(pos: int, chosen_mask: int, excluded_mask: int, used_time: int, cur_gain: float) -> None:
        nonlocal best_gain, best_mask
        if cur_gain > best_gain:
            best_gain = cur_gain
            best_mask = chosen_mask
        if pos == n:
            return
        if fractional_upper_bound(chosen_mask, excluded_mask, budget_minutes - used_time, cur_gain) <= best_gain + 1e-9:
            return

        i = order[pos]
        if ((chosen_mask | excluded_mask) >> i) & 1:
            dfs(pos + 1, chosen_mask, excluded_mask, used_time, cur_gain)
            return

        # Branch 1: Include node i together with any not-yet-included required ancestors
        # (feasible only if none of its required ancestors were excluded)
        if (req_ancestors[i] & excluded_mask) == 0:
            add_mask = ((1 << i) | req_ancestors[i]) & ~chosen_mask
            add_time = sum(times[j] for j in range(n) if (add_mask >> j) & 1)
            if used_time + add_time <= budget_minutes:
                add_gain = sum(gains[j] for j in range(n) if (add_mask >> j) & 1)
                dfs(pos + 1, chosen_mask | add_mask, excluded_mask, used_time + add_time, cur_gain + add_gain)

        # Branch 2: Exclude node i (which also rules out every descendant of i)
        dfs(pos + 1, chosen_mask, excluded_mask | (1 << i) | desc_masks[i], used_time, cur_gain)

    dfs(0, 0, 0, 0, 0.0)

    selected_set = {candidates[i] for i in range(n) if (best_mask >> i) & 1}
    # Order selected concepts topologically, prioritizing highest descendant/node utility first
    sub_g = g.subgraph(selected_set).copy()
    ordered_ids: list[str] = []
    ready = [nid for nid in sub_g.nodes if sub_g.in_degree(nid) == 0]
    while ready:
        ready.sort(
            key=lambda nid: (
                weights.get(nid, 1.0) * (1.0 - marginals.get(nid, 0.5)),
                len(nx.descendants(sub_g, nid)),
            ),
            reverse=True,
        )
        pick = ready.pop(0)
        ordered_ids.append(pick)
        for nxt in list(sub_g.successors(pick)):
            sub_g.remove_edge(pick, nxt)
            if sub_g.in_degree(nxt) == 0:
                ready.append(nxt)

    total_time = sum(node_map[nid].read_minutes for nid in ordered_ids)

    # Baseline 1: Linear document order (read concepts in original document order up to budget)
    lin_time, lin_gain, lin_cand_gain = 0, 0.0, 0.0
    for node in extraction.nodes:
        if lin_time + node.read_minutes <= budget_minutes:
            lin_time += node.read_minutes
            node_gain = weights.get(node.id, 1.0) * (1.0 - marginals.get(node.id, 0.5))
            lin_gain += node_gain
            if node.id in idx_of:
                lin_cand_gain += node_gain

    # Baseline 2: Greedy by gain/minute ignoring prerequisites
    greedy_ids: list[str] = []
    g_time, g_gain = 0, 0.0
    for i in order:
        if g_time + times[i] <= budget_minutes:
            g_time += times[i]
            g_gain += gains[i]
            greedy_ids.append(candidates[i])

    total_possible_gain = sum(gains)
    if total_possible_gain > 1e-6:
        cov_pct = min(100, int(round(100.0 * max(best_gain, 0.0) / total_possible_gain)))
        lin_cov_pct = min(100, int(round(100.0 * max(lin_cand_gain, 0.0) / total_possible_gain)))
    else:
        cov_pct = 100
        lin_cov_pct = 100

    return ReadingPlan(
        ordered_ids=ordered_ids,
        total_minutes=total_time,
        expected_gain=round(max(best_gain, 0.0), 3),
        prereq_violations=_count_prereq_violations(ordered_ids, g, marginals),
        linear_baseline_gain=round(lin_gain, 3),
        greedy_no_prereq_gain=round(g_gain, 3),
        greedy_no_prereq_violations=_count_prereq_violations(greedy_ids, g, marginals),
        coverage_pct=cov_pct,
        linear_coverage_pct=lin_cov_pct,
    )
