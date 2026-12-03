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


def _node_palette(prob: float, on_path: bool) -> tuple[str, str, str, str, str]:
    """Returns (fill, border, accent_bar, text_color, status_label) aligned with user action."""
    if on_path:
        return "#eff6ff", "#1d4ed8", "#1d4ed8", "#1e3a8a", "In your plan"
    if prob >= MASTERY_THRESHOLD:
        return "#f0fdf4", "#15803d", "#15803d", "#14532d", "Already know"
    return "#f8fafc", "#cbd5e1", "#94a3b8", "#334155", "Saved for later"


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
    marginals: dict[str, float],
    path_set: set[str],
    step_of: dict[str, int],
    node_title_by_id: dict[str, str],
    layers: dict[str, int],
    orient: str,
    focus_node_id: str | None = None,
    calibrated: bool = False,
) -> tuple[str, int, int, list[dict]]:
    """Builds the SVG string, natural (width, height), and clickable edge metadata."""
    buckets: dict[int, list[str]] = defaultdict(list)
    for nid, depth in layers.items():
        buckets[depth].append(nid)

    cross_rank: dict[str, float] = {}
    for depth in sorted(buckets.keys()):
        if depth == 0:
            buckets[depth].sort(key=lambda nid: (nid not in path_set, -len(nx.descendants(g, nid))))
        else:
            def _barycenter(nid: str) -> tuple[float, int]:
                preds = [p for p in g.predecessors(nid) if p in cross_rank]
                avg = sum(cross_rank[p] for p in preds) / len(preds) if preds else 0.0
                return (avg, 0 if nid in path_set else 1)
            buckets[depth].sort(key=_barycenter)
        for idx, nid in enumerate(buckets[depth]):
            cross_rank[nid] = float(idx)

    node_w, node_h = 216, 98
    major_gap = 48 if orient == "LR" else 46
    minor_gap = 28 if orient == "LR" else 24
    pad_x, pad_y = 20, 24

    n_depths = max(len(buckets), 1)
    max_breadth = max((len(v) for v in buckets.values()), default=1)

    if orient == "LR":
        svg_w = max(840, pad_x * 2 + n_depths * node_w + (n_depths - 1) * major_gap)
        svg_h = max(270, pad_y * 2 + max_breadth * node_h + (max_breadth - 1) * minor_gap)
    else:
        svg_w = max(640, pad_x * 2 + max_breadth * node_w + (max_breadth - 1) * minor_gap)
        svg_h = max(320, pad_y * 2 + n_depths * node_h + (n_depths - 1) * major_gap)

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
        reason_esc = html.escape(f"Click arrow: {e.reason}")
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
            f'<title>{reason_esc}</title></path>'
            f'</g>'
        )

    node_svgs = []
    for n in extraction.nodes:
        if n.id not in pos:
            continue
        x, y = pos[n.id]
        p = marginals.get(n.id, 0.5)
        pct = int(round(p * 100))
        on_path = n.id in path_set
        is_focus = bool(focus_node_id and n.id == focus_node_id)
        is_known = calibrated and p >= MASTERY_THRESHOLD
        fill, border, accent_bar, ink, _ = _node_palette(p, on_path)
        stroke_w = "2.6" if on_path else "1.6"

        lines = textwrap.wrap(n.title, width=18)[:2]
        if len(lines) == 1:
            title_svg = (
                f'<text x="{x + 17:.1f}" y="{y + 39:.1f}" font-size="16" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
            )
        else:
            title_svg = (
                f'<text x="{x + 17:.1f}" y="{y + 30:.1f}" font-size="15.5" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
                f'<text x="{x + 17:.1f}" y="{y + 49:.1f}" font-size="15.5" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[1])}</text>'
            )

        focus_halo = ""
        focus_badge = ""
        if is_focus:
            focus_halo = (
                f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="{node_w + 10}" height="{node_h + 10}" '
                f'rx="16" fill="none" stroke="#f59e0b" stroke-width="2.4" opacity="0.95" />'
            )
            focus_badge = (
                f'<rect x="{x + 12:.1f}" y="{y - 11:.1f}" width="58" height="22" rx="11" '
                f'fill="#fef3c7" stroke="#d97706" stroke-width="1.4" />'
                f'<text x="{x + 41:.1f}" y="{y + 4:.1f}" text-anchor="middle" '
                f'font-size="11.5" font-weight="700" fill="#92400e">GOAL</text>'
            )

        step_badge = ""
        if on_path:
            step_badge = (
                f'<rect x="{x + node_w - 40:.1f}" y="{y - 11:.1f}" width="38" height="24" rx="12" '
                f'fill="#1d4ed8" />'
                f'<text x="{x + node_w - 21:.1f}" y="{y + 5:.1f}" text-anchor="middle" '
                f'font-size="13" font-weight="700" fill="#ffffff">#{step_of[n.id]}</text>'
            )
        elif is_known:
            step_badge = (
                f'<rect x="{x + node_w - 64:.1f}" y="{y - 11:.1f}" width="62" height="22" rx="11" '
                f'fill="#15803d" />'
                f'<text x="{x + node_w - 33:.1f}" y="{y + 4:.1f}" text-anchor="middle" '
                f'font-size="11.5" font-weight="700" fill="#ffffff">KNOWN ✓</text>'
            )

        bar_w = node_w - 32
        if calibrated:
            meta_txt = f"{pct}% known • {n.read_minutes} min"
            filled_w = max(5.0, bar_w * p)
            if p >= MASTERY_THRESHOLD:
                bar_color = "#15803d"
            elif on_path:
                bar_color = "#2563eb" if p >= 0.40 else "#d97706"
            else:
                bar_color = "#94a3b8"
            bar_svg = (
                f'<rect x="{x + 17:.1f}" y="{y + 81:.1f}" width="{bar_w}" height="6" rx="3" '
                f'fill="#e2e8f0" opacity="0.8" />'
                f'<rect x="{x + 17:.1f}" y="{y + 81:.1f}" width="{filled_w:.1f}" height="6" rx="3" '
                f'fill="{bar_color}" />'
            )
        else:
            meta_txt = f"Not checked yet • {n.read_minutes} min"
            bar_svg = (
                f'<rect x="{x + 17:.1f}" y="{y + 81:.1f}" width="{bar_w}" height="6" rx="3" '
                f'fill="#ffffff" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4 3" />'
            )

        node_svgs.append(
            f'<g class="node-card" data-id="{html.escape(n.id)}" style="cursor:pointer;">'
            f'{focus_halo}'
            f'<rect class="card-bg" x="{x:.1f}" y="{y:.1f}" width="{node_w}" height="{node_h}" rx="12" '
            f'fill="{fill}" stroke="{border}" stroke-width="{stroke_w}" filter="url(#shadow-{suffix})" />'
            f'<rect x="{x + 1:.1f}" y="{y + 10:.1f}" width="4.5" height="{node_h - 20}" rx="2.2" fill="{accent_bar}" />'
            f'{title_svg}'
            f'<text x="{x + 17:.1f}" y="{y + 72:.1f}" font-size="12.5" font-weight="500" fill="{ink}" opacity="0.88">'
            f'{html.escape(meta_txt)}</text>'
            f'{bar_svg}'
            f'{focus_badge}'
            f'{step_badge}'
            f'</g>'
        )

    svg_markup = (
        f'<svg class="dag-svg" data-nat-w="{svg_w}" data-nat-h="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" preserveAspectRatio="xMidYMid meet" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<defs>'
        f'<filter id="shadow-{suffix}" x="-8%" y="-8%" width="116%" height="124%">'
        f'<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.07" />'
        f'</filter>'
        f'<marker id="arrow-muted-{suffix}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#94a3b8" />'
        f'</marker>'
        f'<marker id="arrow-path-{suffix}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1d4ed8" />'
        f'</marker>'
        f'</defs>'
        f'{"".join(edge_svgs)}{"".join(node_svgs)}'
        f'</svg>'
    )
    return svg_markup, svg_w, svg_h, edge_meta


def recommended_iframe_height(extraction: ConceptGraphExtraction) -> int:
    """Computes an uncluttered iframe height so large concept maps and inspector details fit cleanly."""
    g = build_nx_dag(extraction)
    layers = _compute_layers(g)
    buckets: dict[int, int] = defaultdict(int)
    for depth in layers.values():
        buckets[depth] += 1
    max_rows = max(buckets.values(), default=1)
    est_svg_h = max(340, 48 + max_rows * 98 + max(max_rows - 1, 0) * 28)
    return min(720, max(585, est_svg_h + 205))


def build_study_notes_markdown(
    extraction: ConceptGraphExtraction,
    ordered_ids: list[str],
    goal_mode: str,
    total_minutes: int,
) -> str:
    """Formats the personalized ConceptGPS study path as clean downloadable Markdown notes."""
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
        lines.extend(
            [
                f"### Step {idx}: {n.title} ({n.read_minutes} min)",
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
    height_px: int = 630,
    source_type: str = "text",
    focus_node_id: str | None = None,
    source_url: str = "",
    calibrated: bool = False,
) -> str:
    """Returns a self-contained HTML + SVG interactive DAG with responsive zoom, clickable edges, and inspector."""
    g = build_nx_dag(extraction)
    step_of = {nid: idx + 1 for idx, nid in enumerate(path_ids)}
    path_set = set(path_ids)
    layers = _compute_layers(g)
    node_title_by_id = {n.id: n.title for n in extraction.nodes}

    svg_lr, nat_w_lr, _, edge_meta = _build_svg_markup(
        g, extraction, marginals, path_set, step_of, node_title_by_id, layers,
        orient="LR", focus_node_id=focus_node_id, calibrated=calibrated,
    )
    svg_tb, nat_w_tb, _, _ = _build_svg_markup(
        g, extraction, marginals, path_set, step_of, node_title_by_id, layers,
        orient="TB", focus_node_id=focus_node_id, calibrated=calibrated,
    )

    details_map: dict[str, dict] = {}
    for n in extraction.nodes:
        p = marginals.get(n.id, 0.5)
        pct = int(round(p * 100))
        on_path = n.id in path_set
        _, _, _, _, status = _node_palette(p, on_path)

        preds = [node_title_by_id[p_id] for p_id in g.predecessors(n.id) if p_id in node_title_by_id]
        succs = [node_title_by_id[s_id] for s_id in g.successors(n.id) if s_id in node_title_by_id]
        unmastered_parents = [
            node_title_by_id[p_id]
            for p_id in g.predecessors(n.id)
            if p_id in node_title_by_id and marginals.get(p_id, 0.5) < MASTERY_THRESHOLD
        ]
        later_note = ""
        if not on_path and p < MASTERY_THRESHOLD:
            if focus_node_id and focus_node_id in node_title_by_id and n.id != focus_node_id:
                anc_focus = nx.ancestors(g, focus_node_id) | {focus_node_id}
                if n.id not in anc_focus:
                    later_note = f"Not required for your current goal ({node_title_by_id[focus_node_id]})."
            if not later_note:
                if unmastered_parents:
                    prereq_preview = ", ".join(unmastered_parents[:2])
                    later_note = f"Builds on {prereq_preview}. Raise your time limit to unlock it."
                else:
                    later_note = "Outside your current time budget. Raise your time limit to include this step."

        yt_jump_url = ""
        if source_type == "youtube" and source_url:
            secs = timestamp_to_seconds(n.source_location)
            if secs is not None:
                sep = "&" if "?" in source_url else "?"
                yt_jump_url = f"{source_url}{sep}t={secs}s"

        readiness_label = f"{pct}% known • {status}" if calibrated else f"Not checked yet • {status}"
        details_map[n.id] = {
            "title": n.title,
            "location": n.source_location,
            "readiness": readiness_label,
            "read_minutes": n.read_minutes,
            "summary": n.summary,
            "example": n.example,
            "quote": n.source_quote,
            "verified": n.quote_verified,
            "step": step_of.get(n.id),
            "is_focus": bool(focus_node_id and n.id == focus_node_id),
            "later_note": later_note,
            "builds_on": ", ".join(preds[:3]),
            "unlocks": ", ".join(succs[:3]),
            "yt_url": yt_jump_url,
        }

    edges_map = {em["id"]: em for em in edge_meta}
    details_json = json.dumps(details_map)
    edges_json = json.dumps(edges_map)

    if focus_node_id and focus_node_id in details_map:
        default_id = focus_node_id
    else:
        default_id = path_ids[0] if path_ids else (extraction.nodes[0].id if extraction.nodes else "")
    is_video_js = "true" if source_type == "youtube" else "false"
    min_readable_w = min(nat_w_lr, 1020)
    canvas_max_h = max(310, height_px - 225)
    focus_chip = (
        '<span><span class="dot" style="background:#fef3c7;border:2px solid #d97706;"></span><b>GOAL</b> Target idea</span>'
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
    .legend {{ display: flex; flex-wrap: wrap; gap: 10px 16px; font-size: 13px; color: #334155; padding: 11px 16px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; align-items: center; }}
    .dot {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }}
    .hint-chip {{ font-size: 12px; color: #64748b; margin-left: 4px; }}
    .controls {{ margin-left: auto; display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
    .ctrl-btn {{ border: 1px solid #cbd5e1; background: #ffffff; color: #1e293b; border-radius: 8px; padding: 4px 11px; font-size: 12.5px; font-weight: 600; cursor: pointer; transition: all 0.15s ease; }}
    .ctrl-btn:hover {{ background: #f1f5f9; border-color: #94a3b8; }}
    .ctrl-btn.active {{ background: #1d4ed8; color: #ffffff; border-color: #1d4ed8; }}
    .canvas {{ width: 100%; max-height: {canvas_max_h}px; padding: 14px 12px; overflow: auto; background-color: #fcfcfd; background-image: radial-gradient(#e2e8f0 1px, transparent 1px); background-size: 20px 20px; }}
    .dag-pane {{ display: none; }}
    .dag-pane.active {{ display: block; }}
    .dag-svg {{ height: auto; display: block; margin: 0 auto; }}
    .node-card:hover .card-bg {{ filter: brightness(0.97); }}
    .node-card.active .card-bg {{ filter: drop-shadow(0 0 8px rgba(29,78,216,0.28)); }}
    .edge-group:hover .edge-vis {{ stroke: #1d4ed8; stroke-width: 3.2; opacity: 1; }}
    .inspector {{ padding: 14px 18px; background: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 14px; line-height: 1.5; min-height: 148px; }}
    .ins-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 7px; }}
    .ins-title {{ font-weight: 700; font-size: 16.5px; color: #0f172a; letter-spacing: -0.01em; }}
    .pill {{ font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px; background: #e2e8f0; color: #1e293b; text-decoration: none; display: inline-flex; align-items: center; gap: 4px; }}
    .pill-ok {{ background: #dcfce7; color: #166534; }}
    .pill-warn {{ background: #fef3c7; color: #92400e; }}
    .pill-path {{ background: #dbeafe; color: #1d4ed8; }}
    .pill-goal {{ background: #fef3c7; color: #92400e; border: 1px solid #f59e0b; }}
    .ins-summary {{ color: #1e293b; margin-bottom: 6px; }}
    .ins-ex {{ background: #ffffff; border: 1px solid #e2e8f0; border-left: 3px solid #2563eb; border-radius: 0 8px 8px 0; padding: 6px 10px; margin-top: 6px; font-size: 13px; color: #334155; }}
    .ins-meta-row {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 7px; font-size: 12.5px; color: #475569; }}
    .ins-quote {{ color: #475569; font-style: italic; margin-top: 8px; padding-left: 10px; border-left: 3px solid #cbd5e1; font-size: 13px; }}
    .edge-btn {{ border: 1px solid #cbd5e1; background: #ffffff; color: #1d4ed8; border-radius: 999px; padding: 2px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }}
    .edge-btn:hover {{ background: #eff6ff; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="legend">
      <span><span class="dot" style="background:#eff6ff;border:2.5px solid #1d4ed8;"></span><b>#1, #2...</b> In your plan</span>
      <span><span class="dot" style="background:#f0fdf4;border:2px solid #15803d;"></span>Already know</span>
      <span><span class="dot" style="background:#f8fafc;border:2px solid #94a3b8;"></span>Saved for later</span>
      {focus_chip}
      <span class="hint-chip">&bull; Click any box or arrow to inspect</span>
      <div class="controls">
        <button id="btn-orient" class="ctrl-btn" title="Switch between left-to-right and top-to-bottom view">Top-to-Bottom View</button>
        <button id="btn-zoom-out" class="ctrl-btn" title="Zoom out">&minus;</button>
        <button id="btn-fit" class="ctrl-btn" title="Fit whole map on screen">Fit</button>
        <button id="btn-readable" class="ctrl-btn" title="Large readable cards">Large</button>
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
    function showNode(id) {{
      const d = DETAILS[id];
      if (!d) return;
      document.querySelectorAll(".node-card").forEach(el => {{
        el.classList.toggle("active", el.getAttribute("data-id") === id);
      }});
      const stepPill = d.step ? `<span class="pill pill-path">Step #${{d.step}} in your plan</span>` : "";
      const goalPill = d.is_focus ? `<span class="pill pill-goal">Target Goal</span>` : "";
      const locLabel = IS_VIDEO ? `Video at ${{escHtml(d.location)}}` : `Quoted from ${{escHtml(d.location)}}`;
      const warnLabel = IS_VIDEO ? `Check video (${{escHtml(d.location)}})` : `Check source (${{escHtml(d.location)}})`;
      let qPill = d.verified
        ? `<span class="pill pill-ok">${{locLabel}} &check;</span>`
        : `<span class="pill pill-warn">${{warnLabel}}</span>`;
      if (d.yt_url) {{
        qPill = `<a class="pill pill-ok" href="${{escHtml(d.yt_url)}}" target="_blank" rel="noopener">&#9654; ${{locLabel}}</a>`;
      }}
      const exBlock = d.example
        ? `<div class="ins-ex"><b>In practice:</b> ${{escHtml(d.example)}}</div>`
        : "";
      const connParts = [];
      if (d.builds_on) connParts.push(`<b>Builds on:</b> ${{escHtml(d.builds_on)}}`);
      if (d.unlocks) connParts.push(`<b>Unlocks:</b> ${{escHtml(d.unlocks)}}`);
      if (d.later_note) connParts.push(`<span style="color:#b45309;font-weight:500;">${{escHtml(d.later_note)}}</span>`);
      const metaRow = connParts.length ? `<div class="ins-meta-row">${{connParts.join(" &bull; ")}}</div>` : "";
      document.getElementById("inspector").innerHTML =
        `<div class="ins-head">` +
          `<span class="ins-title">${{escHtml(d.title)}}</span>` +
          goalPill +
          stepPill +
          `<span class="pill">${{escHtml(d.readiness)}} &bull; ${{d.read_minutes}} min</span>` +
          qPill +
        `</div>` +
        `<div class="ins-summary">${{escHtml(d.summary)}}</div>` +
        exBlock +
        metaRow +
        `<div class="ins-quote">&ldquo;${{escHtml(d.quote)}}&rdquo;</div>`;
    }}

    function showEdge(edgeId) {{
      const ed = EDGES[edgeId];
      if (!ed) return;
      const badge = ed.on_path
        ? `<span class="pill pill-path">In your study path</span>`
        : `<span class="pill">Prerequisite link</span>`;
      document.getElementById("inspector").innerHTML =
        `<div class="ins-head">` +
          `<span class="ins-title">${{escHtml(ed.source_title)}} &rarr; ${{escHtml(ed.target_title)}}</span>` +
          badge +
        `</div>` +
        `<div class="ins-summary"><b>Why this comes first:</b> ${{escHtml(ed.reason)}}</div>` +
        `<div class="ins-meta-row">` +
          `<button class="edge-btn" onclick="showNode('${{escHtml(ed.source_id)}}')">Inspect ${{escHtml(ed.source_title)}}</button>` +
          `<button class="edge-btn" onclick="showNode('${{escHtml(ed.target_id)}}')">Inspect ${{escHtml(ed.target_title)}}</button>` +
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
        // Fit whole graph cleanly when all cards stay >= ~70% readable; otherwise pan cleanly at Large
        effective = (natW <= availW * 1.52) ? "fit" : "large";
      }}
      document.getElementById("btn-fit").classList.toggle("active", effective === "fit");
      document.getElementById("btn-readable").classList.toggle("active", effective === "large");

      if (effective === "fit") {{
        svg.style.width = "100%";
        svg.style.minWidth = "0px";
      }} else if (effective === "large") {{
        const targetMin = currentOrient === "lr" ? Math.min(natW, {min_readable_w}) : Math.min(natW, 620);
        svg.style.width = "100%";
        svg.style.minWidth = targetMin + "px";
      }} else {{
        svg.style.width = customWidth + "px";
        svg.style.minWidth = customWidth + "px";
      }}
    }}

    document.getElementById("btn-orient").addEventListener("click", () => {{
      currentOrient = currentOrient === "lr" ? "tb" : "lr";
      document.getElementById("pane-lr").classList.toggle("active", currentOrient === "lr");
      document.getElementById("pane-tb").classList.toggle("active", currentOrient === "tb");
      document.getElementById("btn-orient").textContent =
        currentOrient === "lr" ? "Top-to-Bottom View" : "Left-to-Right View";
      applySizing();
    }});

    document.getElementById("btn-fit").addEventListener("click", () => {{
      zoomMode = "fit";
      applySizing();
    }});
    document.getElementById("btn-readable").addEventListener("click", () => {{
      zoomMode = "large";
      applySizing();
    }});
    document.getElementById("btn-zoom-in").addEventListener("click", () => {{
      const pane = document.getElementById("pane-" + currentOrient);
      const svg = pane.querySelector("svg");
      const curW = svg.getBoundingClientRect().width || {nat_w_lr};
      zoomMode = "custom";
      customWidth = Math.min(Math.round(curW * 1.22), Math.max({nat_w_lr}, {nat_w_tb}) * 1.7);
      applySizing();
    }});
    document.getElementById("btn-zoom-out").addEventListener("click", () => {{
      const pane = document.getElementById("pane-" + currentOrient);
      const svg = pane.querySelector("svg");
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
      el.addEventListener("click", (ev) => {{
        ev.stopPropagation();
        showEdge(eid);
      }});
    }});
    window.addEventListener("resize", () => {{ if (zoomMode === "auto") applySizing(); }});
    applySizing();
    showNode({json.dumps(default_id)});
  </script>
</body>
</html>"""
