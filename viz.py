"""Self-contained interactive SVG hierarchical DAG renderer (zero external CDN dependencies)."""

from __future__ import annotations

import html
import json
import textwrap
from collections import defaultdict

import networkx as nx

from cs221_engine import MASTERY_THRESHOLD, build_nx_dag
from ingest import timestamp_to_seconds
from models import ConceptGraphExtraction

NODE_W, NODE_H = 216, 86

# fill, border, left stripe, ink, stroke width, dash pattern
STATUS_STYLE = {
    "route": ("#eff6ff", "#1d4ed8", "#1d4ed8", "#1e3a8a", "2.6", ""),
    "done": ("#f8fafc", "#1d4ed8", "#15803d", "#1e3a8a", "2.0", ""),
    "known": ("#f0fdf4", "#15803d", "#15803d", "#14532d", "1.8", ""),
    "probably_known": ("#f7fdf9", "#4ade80", "#4ade80", "#14532d", "1.8", "6 4"),
    "later": ("#f8fafc", "#cbd5e1", "#94a3b8", "#334155", "1.6", ""),
}


def join_titles(titles: list[str]) -> str:
    """Joins titles the way a person would say them: "A", "A and B", "A, B, and C"."""
    titles = [t for t in titles if t]
    if len(titles) <= 1:
        return "".join(titles)
    if len(titles) == 2:
        return f"{titles[0]} and {titles[1]}"
    return ", ".join(titles[:-1]) + f", and {titles[-1]}"


def node_status(
    nid: str,
    prob: float,
    path_set: set[str],
    done_ids: set[str],
    inferred_known_ids: set[str],
) -> str:
    """Classifies a concept for display: on the route, done, known, probably known, or not in this route."""
    if nid in path_set:
        return "done" if nid in done_ids else "route"
    if prob >= MASTERY_THRESHOLD:
        return "probably_known" if nid in inferred_known_ids else "known"
    return "later"


def _compute_layers(g: nx.DiGraph) -> dict[str, int]:
    """Assigns each node to its longest-path topological column (or row in TB mode)."""
    layers: dict[str, int] = {}
    for nid in nx.topological_sort(g):
        preds = list(g.predecessors(nid))
        layers[nid] = 0 if not preds else max(layers[p] + 1 for p in preds)
    return layers


def _build_svg_markup(
    g: nx.DiGraph,
    extraction: ConceptGraphExtraction,
    status_of: dict[str, str],
    path_set: set[str],
    step_of: dict[str, int],
    node_title_by_id: dict[str, str],
    layers: dict[str, int],
    orient: str,
    focus_node_id: str | None,
    not_needed_ids: set[str],
) -> tuple[str, int, int, list[dict]]:
    """Builds the SVG string, natural (width, height), and clickable edge metadata."""
    buckets: dict[int, list[str]] = defaultdict(list)
    for nid, depth in layers.items():
        buckets[depth].append(nid)

    # Stable layout: positions depend only on the graph, so boxes never jump when the route changes.
    # Roots with more descendants go first; deeper levels use barycenter ordering to reduce crossings.
    doc_order = {n.id: i for i, n in enumerate(extraction.nodes)}
    cross_rank: dict[str, float] = {}
    for depth in sorted(buckets.keys()):
        if depth == 0:
            buckets[depth].sort(key=lambda nid: (-len(nx.descendants(g, nid)), doc_order.get(nid, 0)))
        else:
            def _barycenter(nid: str) -> tuple[float, int]:
                preds = [p for p in g.predecessors(nid) if p in cross_rank]
                avg = sum(cross_rank[p] for p in preds) / len(preds) if preds else 0.0
                return (avg, doc_order.get(nid, 0))
            buckets[depth].sort(key=_barycenter)
        for idx, nid in enumerate(buckets[depth]):
            cross_rank[nid] = float(idx)

    node_w, node_h = NODE_W, NODE_H
    major_gap = 48 if orient == "LR" else 46
    minor_gap = 28 if orient == "LR" else 24
    pad_x, pad_y = 20, 24

    n_depths = max(len(buckets), 1)
    max_breadth = max((len(v) for v in buckets.values()), default=1)

    if orient == "LR":
        svg_w = max(840, pad_x * 2 + n_depths * node_w + (n_depths - 1) * major_gap)
        svg_h = max(250, pad_y * 2 + max_breadth * node_h + (max_breadth - 1) * minor_gap)
    else:
        svg_w = max(640, pad_x * 2 + max_breadth * node_w + (max_breadth - 1) * minor_gap)
        svg_h = max(300, pad_y * 2 + n_depths * node_h + (n_depths - 1) * major_gap)

    pos: dict[str, tuple[float, float]] = {}
    for depth, nids in buckets.items():
        if orient == "LR":
            col_h = len(nids) * node_h + (len(nids) - 1) * minor_gap
            start_y = (svg_h - col_h) / 2.0
            x = pad_x + depth * (node_w + major_gap)
            for idx, nid in enumerate(nids):
                pos[nid] = (x, start_y + idx * (node_h + minor_gap))
        else:
            row_w = len(nids) * node_w + (len(nids) - 1) * minor_gap
            start_x = (svg_w - row_w) / 2.0
            y = pad_y + depth * (node_h + major_gap)
            for idx, nid in enumerate(nids):
                pos[nid] = (start_x + idx * (node_w + minor_gap), y)

    suffix = orient.lower()
    edge_svgs = []
    edge_meta: list[dict] = []
    for e_idx, e in enumerate(extraction.edges):
        if e.source not in pos or e.target not in pos:
            continue
        x1, y1 = pos[e.source]
        x2, y2 = pos[e.target]
        if orient == "LR":
            sx, sy = x1 + node_w, y1 + node_h / 2.0
            tx, ty = x2 - 5, y2 + node_h / 2.0
            cx1, cy1 = sx + (tx - sx) * 0.45, sy
            cx2, cy2 = tx - (tx - sx) * 0.45, ty
        else:
            sx, sy = x1 + node_w / 2.0, y1 + node_h
            tx, ty = x2 + node_w / 2.0, y2 - 5
            cx1, cy1 = sx, sy + (ty - sy) * 0.45
            cx2, cy2 = tx, ty - (ty - sy) * 0.45

        on_path = e.source in path_set and e.target in path_set
        stroke = "#1d4ed8" if on_path else "#94a3b8"
        width = "3.0" if on_path else "1.8"
        marker = f"url(#arrow-path-{suffix})" if on_path else f"url(#arrow-muted-{suffix})"
        d_path = f"M {sx:.1f} {sy:.1f} C {cx1:.1f} {cy1:.1f}, {cx2:.1f} {cy2:.1f}, {tx:.1f} {ty:.1f}"
        edge_id = f"e{e_idx}"
        edge_meta.append(
            {
                "id": edge_id,
                "source_id": e.source,
                "target_id": e.target,
                "source_title": node_title_by_id.get(e.source, e.source),
                "target_title": node_title_by_id.get(e.target, e.target),
                "reason": e.reason,
                "on_path": on_path,
            }
        )
        edge_svgs.append(
            f'<g class="edge-group" data-edge="{edge_id}" style="cursor:pointer;">'
            f'<path class="edge-vis" d="{d_path}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'marker-end="{marker}" opacity="{0.95 if on_path else 0.72}" />'
            f'<path d="{d_path}" fill="none" stroke="transparent" stroke-width="14">'
            f'<title>{html.escape("Why this comes first: " + e.reason)}</title></path>'
            f"</g>"
        )

    node_svgs = []
    for n in extraction.nodes:
        if n.id not in pos:
            continue
        x, y = pos[n.id]
        status = status_of[n.id]
        fill, border, stripe, ink, stroke_w, dash = STATUS_STYLE[status]
        is_focus = bool(focus_node_id and n.id == focus_node_id)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""

        lines = textwrap.wrap(n.title, width=19)[:2]
        if len(lines) == 1:
            title_svg = (
                f'<text x="{x + 17:.1f}" y="{y + 37:.1f}" font-size="16" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
            )
        else:
            title_svg = (
                f'<text x="{x + 17:.1f}" y="{y + 29:.1f}" font-size="15.5" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
                f'<text x="{x + 17:.1f}" y="{y + 48:.1f}" font-size="15.5" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[1])}</text>'
            )

        if status == "route":
            meta_txt = f"{n.read_minutes} min"
        elif status == "done":
            meta_txt = f"Done \u00b7 {n.read_minutes} min"
        elif status == "known":
            meta_txt = "Known \u00b7 skipped"
        elif status == "probably_known":
            meta_txt = "Probably known \u00b7 skipped"
        elif n.id in not_needed_ids:
            meta_txt = "Not needed for your goal"
        else:
            meta_txt = f"{n.read_minutes} min \u00b7 not in route"

        focus_halo = ""
        focus_badge = ""
        if is_focus:
            focus_halo = (
                f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="{node_w + 10}" height="{node_h + 10}" '
                f'rx="16" fill="none" stroke="#f59e0b" stroke-width="2.4" opacity="0.95" />'
            )
            focus_badge = (
                f'<rect x="{x + 12:.1f}" y="{y - 11:.1f}" width="80" height="22" rx="11" '
                f'fill="#fef3c7" stroke="#d97706" stroke-width="1.4" />'
                f'<text x="{x + 52:.1f}" y="{y + 4:.1f}" text-anchor="middle" '
                f'font-size="11.5" font-weight="700" fill="#92400e">YOUR GOAL</text>'
            )

        badge = ""
        if status == "route":
            badge = (
                f'<rect x="{x + node_w - 40:.1f}" y="{y - 11:.1f}" width="38" height="24" rx="12" fill="#1d4ed8" />'
                f'<text x="{x + node_w - 21:.1f}" y="{y + 5:.1f}" text-anchor="middle" '
                f'font-size="13" font-weight="700" fill="#ffffff">#{step_of[n.id]}</text>'
            )
        elif status == "done":
            badge = (
                f'<rect x="{x + node_w - 50:.1f}" y="{y - 11:.1f}" width="48" height="24" rx="12" fill="#15803d" />'
                f'<text x="{x + node_w - 26:.1f}" y="{y + 5:.1f}" text-anchor="middle" '
                f'font-size="13" font-weight="700" fill="#ffffff">\u2713 {step_of[n.id]}</text>'
            )
        elif status in ("known", "probably_known"):
            badge_fill = "#15803d" if status == "known" else "#4ade80"
            badge = (
                f'<circle cx="{x + node_w - 14:.1f}" cy="{y:.1f}" r="11" fill="{badge_fill}" />'
                f'<path d="M {x + node_w - 19:.1f} {y:.1f} l 3.5 3.5 l 6 -7" stroke="#ffffff" stroke-width="2.2" '
                f'fill="none" stroke-linecap="round" stroke-linejoin="round" />'
            )

        node_svgs.append(
            f'<g class="node-card" data-id="{html.escape(n.id)}" style="cursor:pointer;">'
            f"{focus_halo}"
            f'<rect class="card-bg" x="{x:.1f}" y="{y:.1f}" width="{node_w}" height="{node_h}" rx="12" '
            f'fill="{fill}" stroke="{border}" stroke-width="{stroke_w}"{dash_attr} filter="url(#shadow-{suffix})" />'
            f'<rect x="{x + 1:.1f}" y="{y + 10:.1f}" width="4.5" height="{node_h - 20}" rx="2.2" fill="{stripe}" />'
            f"{title_svg}"
            f'<text x="{x + 17:.1f}" y="{y + 70:.1f}" font-size="12.5" font-weight="600" fill="{ink}" opacity="0.85">'
            f"{html.escape(meta_txt)}</text>"
            f"{focus_badge}"
            f"{badge}"
            f"</g>"
        )

    svg_markup = (
        f'<svg class="dag-svg" data-nat-w="{svg_w}" data-nat-h="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" preserveAspectRatio="xMidYMid meet" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f"<defs>"
        f'<filter id="shadow-{suffix}" x="-8%" y="-8%" width="116%" height="124%">'
        f'<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.07" />'
        f"</filter>"
        f'<marker id="arrow-muted-{suffix}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#94a3b8" />'
        f"</marker>"
        f'<marker id="arrow-path-{suffix}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1d4ed8" />'
        f"</marker>"
        f"</defs>"
        f'{"".join(edge_svgs)}{"".join(node_svgs)}'
        f"</svg>"
    )
    return svg_markup, svg_w, svg_h, edge_meta


INSPECTOR_H = 262
LEGEND_H = 50
TYPICAL_CANVAS_W = 1182  # inner map width at the app's max content width
FIT_LIMIT = 1.3  # fit the whole map when boxes keep at least ~77% of their natural size


def recommended_iframe_height(extraction: ConceptGraphExtraction) -> int:
    """Sizes the iframe so the map, legend, and details panel all show without inner scrolling."""
    g = build_nx_dag(extraction)
    layers = _compute_layers(g)
    buckets: dict[int, int] = defaultdict(int)
    for depth in layers.values():
        buckets[depth] += 1
    n_depths = max(len(buckets), 1)
    max_rows = max(buckets.values(), default=1)
    natural_w = max(840, 40 + n_depths * NODE_W + (n_depths - 1) * 48)
    natural_h = max(250, 48 + max_rows * NODE_H + max(max_rows - 1, 0) * 28)
    if natural_w <= TYPICAL_CANVAS_W * FIT_LIMIT:
        scale = min(1.1, TYPICAL_CANVAS_W / natural_w)
    else:
        scale = 0.95
    canvas_h = min(int(natural_h * max(scale, 0.95)) + 40, 560)
    return canvas_h + LEGEND_H + INSPECTOR_H + 6


def build_study_notes_markdown(
    extraction: ConceptGraphExtraction,
    ordered_ids: list[str],
    goal_mode: str,
    total_minutes: int,
    done_ids: set[str] | None = None,
) -> str:
    """Formats the personalized ConceptGPS study route as clean downloadable Markdown notes."""
    done = done_ids or set()
    node_map = {n.id: n for n in extraction.nodes}
    lines = [
        f"# {extraction.doc_title}",
        "",
        f"**Goal:** {goal_mode} ({len(ordered_ids)} steps, {total_minutes} min)",
        "",
        f"> {extraction.doc_thesis}",
        "",
        "## Personalized Study Plan",
        "",
    ]
    for idx, nid in enumerate(ordered_ids, start=1):
        n = node_map[nid]
        mark = " (done)" if nid in done else ""
        lines.extend(
            [
                f"### Step {idx}: {n.title} ({n.read_minutes} min){mark}",
                n.summary,
                "",
                f"- **In practice:** {n.example}",
                f'- **Source ({n.source_location}):** "{n.source_quote}"',
                "",
            ]
        )
    return "\n".join(lines)


def render_concept_dag_html(
    extraction: ConceptGraphExtraction,
    marginals: dict[str, float],
    path_ids: list[str],
    height_px: int = 640,
    source_type: str = "text",
    focus_node_id: str | None = None,
    source_url: str = "",
    done_ids: set[str] | None = None,
    inferred_known_ids: set[str] | None = None,
) -> str:
    """Returns a self-contained HTML + SVG interactive map with zoom, layout toggle, and a details panel."""
    g = build_nx_dag(extraction)
    done = done_ids or set()
    inferred = inferred_known_ids or set()
    step_of = {nid: idx + 1 for idx, nid in enumerate(path_ids)}
    path_set = set(path_ids)
    layers = _compute_layers(g)
    node_title_by_id = {n.id: n.title for n in extraction.nodes}
    status_of = {
        n.id: node_status(n.id, marginals.get(n.id, 0.5), path_set, done, inferred) for n in extraction.nodes
    }

    not_needed_ids: set[str] = set()
    if focus_node_id and focus_node_id in g:
        needed = nx.ancestors(g, focus_node_id) | {focus_node_id}
        not_needed_ids = {n.id for n in extraction.nodes if n.id not in needed}

    svg_lr, nat_w_lr, _, edge_meta = _build_svg_markup(
        g, extraction, status_of, path_set, step_of, node_title_by_id, layers,
        orient="LR", focus_node_id=focus_node_id, not_needed_ids=not_needed_ids,
    )
    svg_tb, nat_w_tb, _, _ = _build_svg_markup(
        g, extraction, status_of, path_set, step_of, node_title_by_id, layers,
        orient="TB", focus_node_id=focus_node_id, not_needed_ids=not_needed_ids,
    )

    details_map: dict[str, dict] = {}
    for n in extraction.nodes:
        status = status_of[n.id]
        preds = [node_title_by_id[p] for p in g.predecessors(n.id) if p in node_title_by_id]
        succs = [node_title_by_id[s] for s in g.successors(n.id) if s in node_title_by_id]

        if status == "route":
            status_label = f"Step {step_of[n.id]} of your route"
            note = f"The example and source quote are in step {step_of[n.id]} below."
        elif status == "done":
            status_label = f"Step {step_of[n.id]} \u00b7 done"
            note = "You marked this step done."
        elif status == "known":
            status_label = "Known \u00b7 skipped"
            note = "You know this already, so your route skips it."
        elif status == "probably_known":
            status_label = "Probably known \u00b7 skipped"
            # The guess runs backward: knowing an idea that builds on this one suggests you know this one too
            known_later = sorted(
                (d for d in nx.descendants(g, n.id) if d in node_title_by_id and status_of.get(d) == "known"),
                key=lambda d: (layers.get(d, 0), node_title_by_id[d]),
            )
            if known_later:
                shown = [node_title_by_id[d] for d in known_later[:2]]
                verb = "builds" if len(shown) == 1 else "build"
                note = f"You know {join_titles(shown)}, which {verb} on this. Not sure? Add it back in step 1."
            else:
                note = "What you told us suggests you know this already. Not sure? Add it back in step 1."
        elif n.id in not_needed_ids:
            status_label = "Not in this route"
            note = f"Not needed to understand {node_title_by_id.get(focus_node_id, 'your goal')}."
        else:
            status_label = "Not in this route"
            note = "Add a few more minutes in step 1 to include it."

        yt_jump_url = ""
        if source_type == "youtube" and source_url:
            secs = timestamp_to_seconds(n.source_location)
            if secs is not None:
                sep = "&" if "?" in source_url else "?"
                yt_jump_url = f"{source_url}{sep}t={secs}s"

        # Route steps already show their example and quote in the study steps under the map,
        # so the details panel keeps to the summary and how the idea connects, without repeating them
        in_route = status in ("route", "done")
        details_map[n.id] = {
            "title": n.title,
            "status": status,
            "status_label": status_label,
            "minutes": n.read_minutes,
            "summary": n.summary,
            "example": "" if in_route else n.example,
            "quote": "" if in_route else n.source_quote,
            "location": n.source_location,
            "verified": n.quote_verified,
            "is_focus": bool(focus_node_id and n.id == focus_node_id),
            "note": note,
            "builds_on": ", ".join(preds[:3]),
            "unlocks": ", ".join(succs[:3]),
            "yt_url": yt_jump_url,
        }

    edges_map = {em["id"]: em for em in edge_meta}
    # Escape "</" so document text can never close the <script> block early
    details_json = json.dumps(details_map).replace("</", "<\\/")
    edges_json = json.dumps(edges_map).replace("</", "<\\/")

    is_video_js = "true" if source_type == "youtube" else "false"
    min_readable_w = min(nat_w_lr, 1020)
    canvas_h = max(240, height_px - LEGEND_H - INSPECTOR_H - 6)
    focus_chip = (
        '<span><span class="dot" style="background:#fef3c7;border:2px solid #d97706;"></span>Your goal</span>'
        if focus_node_id
        else ""
    )

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif; background: transparent; color: #0f172a; }}
    .wrap {{ border: 1px solid #e2e8f0; border-radius: 16px; background: #ffffff; overflow: hidden; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04); }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 10px 18px; font-size: 14.5px; color: #334155; padding: 12px 18px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; align-items: center; }}
    .dot {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 7px; vertical-align: middle; }}
    .controls {{ margin-left: auto; display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
    .ctrl-btn {{ border: 1px solid #cbd5e1; background: #ffffff; color: #1e293b; border-radius: 8px; padding: 5px 12px; font-size: 13.5px; font-weight: 600; cursor: pointer; transition: all 0.15s ease; }}
    .ctrl-btn:hover {{ background: #f1f5f9; border-color: #94a3b8; }}
    .ctrl-btn.active {{ background: #1d4ed8; color: #ffffff; border-color: #1d4ed8; }}
    .canvas {{ width: 100%; height: {canvas_h}px; padding: 14px 12px; overflow: auto; background-color: #fcfcfd; background-image: radial-gradient(#e2e8f0 1px, transparent 1px); background-size: 20px 20px; }}
    .dag-pane {{ display: none; }}
    .dag-pane.active {{ display: block; }}
    .dag-svg {{ height: auto; display: block; margin: 0 auto; }}
    .node-card:hover .card-bg {{ filter: brightness(0.97); }}
    .node-card.active .card-bg {{ filter: drop-shadow(0 0 8px rgba(29,78,216,0.30)); }}
    .edge-group:hover .edge-vis {{ stroke: #1d4ed8; stroke-width: 3.2; opacity: 1; }}
    .inspector {{ padding: 16px 20px; background: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 16px; line-height: 1.6; height: {INSPECTOR_H}px; overflow-y: auto; }}
    .ins-empty {{ color: #64748b; font-size: 16px; display: flex; align-items: center; gap: 10px; height: 100%; justify-content: center; text-align: center; }}
    .ins-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 9px; }}
    .ins-title {{ font-weight: 700; font-size: 19px; color: #0f172a; letter-spacing: -0.01em; }}
    .pill {{ font-size: 13.5px; font-weight: 600; padding: 3px 11px; border-radius: 999px; background: #e2e8f0; color: #1e293b; text-decoration: none; display: inline-flex; align-items: center; gap: 4px; white-space: nowrap; }}
    .pill-ok {{ background: #dcfce7; color: #166534; }}
    .pill-warn {{ background: #fef3c7; color: #92400e; }}
    .pill-path {{ background: #dbeafe; color: #1d4ed8; }}
    .pill-goal {{ background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }}
    .pill-soft {{ background: #f0fdf4; color: #166534; border: 1px dashed #4ade80; }}
    .ins-summary {{ color: #1e293b; font-size: 17px; line-height: 1.65; margin-bottom: 8px; max-width: 900px; }}
    .ins-ex {{ background: #ffffff; border: 1px solid #e2e8f0; border-left: 3px solid #2563eb; border-radius: 0 8px 8px 0; padding: 9px 13px; margin-top: 8px; font-size: 16px; line-height: 1.6; color: #334155; max-width: 900px; }}
    .ins-meta-row {{ display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 9px; font-size: 15px; color: #475569; }}
    .ins-note {{ color: #475569; font-weight: 500; }}
    .ins-note-ok {{ color: #166534; }}
    .ins-note-warn {{ color: #92400e; }}
    .ins-quote {{ color: #475569; font-style: italic; margin-top: 10px; padding-left: 12px; border-left: 3px solid #cbd5e1; font-size: 15.5px; line-height: 1.6; max-width: 900px; }}
    .edge-btn {{ border: 1px solid #cbd5e1; background: #ffffff; color: #1d4ed8; border-radius: 999px; padding: 3px 12px; font-size: 14px; font-weight: 600; cursor: pointer; }}
    .edge-btn:hover {{ background: #eff6ff; }}
    @media (max-width: 560px) {{
      .legend {{ font-size: 13px; gap: 6px 10px; padding: 9px 12px; }}
      .ctrl-btn {{ padding: 3px 8px; font-size: 12.5px; }}
      .inspector {{ padding: 12px 14px; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="legend">
      <span><span class="dot" style="background:#eff6ff;border:2.5px solid #1d4ed8;"></span><b>#1, #2&hellip;</b> Your route</span>
      <span><span class="dot" style="background:#f0fdf4;border:2px solid #15803d;"></span>Known, skipped</span>
      <span><span class="dot" style="background:#f8fafc;border:2px solid #94a3b8;"></span>Not in this route</span>
      {focus_chip}
      <div class="controls">
        <button id="btn-orient" class="ctrl-btn" title="Switch between left-to-right and top-to-bottom layout">Top-to-Bottom View</button>
        <button id="btn-zoom-out" class="ctrl-btn" title="Zoom out">&minus;</button>
        <button id="btn-fit" class="ctrl-btn" title="Fit the whole map">Fit</button>
        <button id="btn-readable" class="ctrl-btn" title="Large, easy-to-read boxes">Large</button>
        <button id="btn-zoom-in" class="ctrl-btn" title="Zoom in">+</button>
      </div>
    </div>
    <div class="canvas" id="canvas">
      <div id="pane-lr" class="dag-pane active">{svg_lr}</div>
      <div id="pane-tb" class="dag-pane">{svg_tb}</div>
    </div>
    <div id="inspector" class="inspector"></div>
  </div>
  <script>
    const DETAILS = {details_json};
    const EDGES = {edges_json};
    const IS_VIDEO = {is_video_js};
    let currentOrient = "lr";
    let zoomMode = "auto";  // "auto", "fit", "large", or "custom"
    let customWidth = {min_readable_w};

    function escHtml(s) {{
      return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
    }}
    function statusPill(d) {{
      if (d.status === "route") return `<span class="pill pill-path">${{escHtml(d.status_label)}}</span>`;
      if (d.status === "done" || d.status === "known") return `<span class="pill pill-ok">${{escHtml(d.status_label)}}</span>`;
      if (d.status === "probably_known") return `<span class="pill pill-soft">${{escHtml(d.status_label)}}</span>`;
      return `<span class="pill">${{escHtml(d.status_label)}}</span>`;
    }}
    function showNode(id) {{
      const d = DETAILS[id];
      if (!d) return;
      document.querySelectorAll(".node-card").forEach(el => {{
        el.classList.toggle("active", el.getAttribute("data-id") === id);
      }});
      const goalPill = d.is_focus ? `<span class="pill pill-goal">Your goal</span>` : "";
      const locLabel = IS_VIDEO ? `Said at ${{escHtml(d.location)}}` : `Quoted from ${{escHtml(d.location)}}`;
      const warnLabel = IS_VIDEO ? `Check the video near ${{escHtml(d.location)}}` : `Check ${{escHtml(d.location)}} in the source`;
      let srcPill = d.verified
        ? `<span class="pill pill-ok">${{locLabel}} &check;</span>`
        : `<span class="pill pill-warn">${{warnLabel}}</span>`;
      if (d.yt_url) {{
        srcPill = `<a class="pill pill-ok" href="${{escHtml(d.yt_url)}}" target="_blank" rel="noopener">&#9654; Watch at ${{escHtml(d.location)}}</a>`;
      }}
      const exBlock = d.example ? `<div class="ins-ex"><b>In practice:</b> ${{escHtml(d.example)}}</div>` : "";
      const parts = [];
      if (d.builds_on) parts.push(`<span><b>Builds on:</b> ${{escHtml(d.builds_on)}}</span>`);
      if (d.unlocks) parts.push(`<span><b>Leads to:</b> ${{escHtml(d.unlocks)}}</span>`);
      if (d.note) {{
        const tone = (d.status === "later") ? "ins-note-warn" : ((d.status === "route") ? "" : "ins-note-ok");
        parts.push(`<span class="ins-note ${{tone}}">${{escHtml(d.note)}}</span>`);
      }}
      const metaRow = parts.length ? `<div class="ins-meta-row">${{parts.join("")}}</div>` : "";
      const quoteBlock = d.quote ? `<div class="ins-quote">&ldquo;${{escHtml(d.quote)}}&rdquo;</div>` : "";
      document.getElementById("inspector").innerHTML =
        `<div class="ins-head">` +
          `<span class="ins-title">${{escHtml(d.title)}}</span>` +
          goalPill + statusPill(d) +
          `<span class="pill">${{d.minutes}} min</span>` +
          srcPill +
        `</div>` +
        `<div class="ins-summary">${{escHtml(d.summary)}}</div>` +
        exBlock + metaRow + quoteBlock;
    }}

    function showEdge(edgeId) {{
      const ed = EDGES[edgeId];
      if (!ed) return;
      const badge = ed.on_path
        ? `<span class="pill pill-path">On your route</span>`
        : `<span class="pill">Prerequisite link</span>`;
      document.getElementById("inspector").innerHTML =
        `<div class="ins-head">` +
          `<span class="ins-title">${{escHtml(ed.source_title)}} &rarr; ${{escHtml(ed.target_title)}}</span>` +
          badge +
        `</div>` +
        `<div class="ins-summary"><b>Why this comes first:</b> ${{escHtml(ed.reason)}}</div>` +
        `<div class="ins-meta-row">` +
          `<button class="edge-btn" onclick="showNode('${{escHtml(ed.source_id)}}')">Open ${{escHtml(ed.source_title)}}</button>` +
          `<button class="edge-btn" onclick="showNode('${{escHtml(ed.target_id)}}')">Open ${{escHtml(ed.target_title)}}</button>` +
        `</div>`;
    }}

    function applySizing() {{
      const canvas = document.getElementById("canvas");
      const pane = document.getElementById("pane-" + currentOrient);
      const svg = pane.querySelector("svg");
      const natW = parseFloat(svg.getAttribute("data-nat-w")) || 980;
      const availW = canvas.clientWidth || 920;

      let effective = zoomMode;
      if (effective === "auto") {{
        // Fit the whole map when boxes stay readable; otherwise keep boxes large and let the map scroll sideways
        effective = (natW <= availW * {FIT_LIMIT}) ? "fit" : "large";
      }}
      document.getElementById("btn-fit").classList.toggle("active", effective === "fit");
      document.getElementById("btn-readable").classList.toggle("active", effective === "large");

      if (effective === "fit") {{
        svg.style.width = "100%";
        svg.style.minWidth = "0px";
        svg.style.maxWidth = Math.round(natW * 1.1) + "px";
      }} else if (effective === "large") {{
        const largeW = currentOrient === "lr" ? Math.max(availW - 4, Math.round(natW * 0.95)) : Math.min(natW, Math.max(availW - 4, 620));
        svg.style.width = largeW + "px";
        svg.style.minWidth = largeW + "px";
        svg.style.maxWidth = "none";
      }} else {{
        svg.style.width = customWidth + "px";
        svg.style.minWidth = customWidth + "px";
        svg.style.maxWidth = "none";
      }}
    }}

    function layoutFrame() {{
      // Let the map fill whatever height the legend and details panel leave inside the frame
      const legend = document.querySelector(".legend");
      const insp = document.getElementById("inspector");
      const room = window.innerHeight - legend.offsetHeight - insp.offsetHeight - 4;
      if (room > 200) document.getElementById("canvas").style.height = room + "px";
    }}

    document.getElementById("btn-orient").addEventListener("click", () => {{
      currentOrient = currentOrient === "lr" ? "tb" : "lr";
      document.getElementById("pane-lr").classList.toggle("active", currentOrient === "lr");
      document.getElementById("pane-tb").classList.toggle("active", currentOrient === "tb");
      document.getElementById("btn-orient").textContent =
        currentOrient === "lr" ? "Top-to-Bottom View" : "Left-to-Right View";
      applySizing();
    }});
    document.getElementById("btn-fit").addEventListener("click", () => {{ zoomMode = "fit"; applySizing(); }});
    document.getElementById("btn-readable").addEventListener("click", () => {{ zoomMode = "large"; applySizing(); }});
    document.getElementById("btn-zoom-in").addEventListener("click", () => {{
      const svg = document.getElementById("pane-" + currentOrient).querySelector("svg");
      const curW = svg.getBoundingClientRect().width || {nat_w_lr};
      zoomMode = "custom";
      customWidth = Math.min(Math.round(curW * 1.22), Math.max({nat_w_lr}, {nat_w_tb}) * 1.7);
      applySizing();
    }});
    document.getElementById("btn-zoom-out").addEventListener("click", () => {{
      const svg = document.getElementById("pane-" + currentOrient).querySelector("svg");
      const curW = svg.getBoundingClientRect().width || {nat_w_lr};
      zoomMode = "custom";
      customWidth = Math.max(Math.round(curW * 0.82), 520);
      applySizing();
    }});

    document.querySelectorAll(".node-card").forEach(el => {{
      const id = el.getAttribute("data-id");
      el.addEventListener("mouseenter", () => showNode(id));
      el.addEventListener("click", () => showNode(id));
    }});
    document.querySelectorAll(".edge-group").forEach(el => {{
      const eid = el.getAttribute("data-edge");
      el.addEventListener("click", (ev) => {{ ev.stopPropagation(); showEdge(eid); }});
    }});
    window.addEventListener("resize", () => {{ layoutFrame(); if (zoomMode === "auto") applySizing(); }});
    applySizing();
    // Start with a short prompt instead of repeating step 1, which is shown in full under the map
    document.getElementById("inspector").innerHTML =
      `<div class="ins-empty">Click any box to see what the idea means and how it fits your route. Click an arrow to see why one idea comes first.</div>`;
    layoutFrame();
  </script>
</body>
</html>"""
