"""Self-contained interactive SVG hierarchical DAG renderer (zero external CDN dependencies)."""

from __future__ import annotations

import html
import json
import textwrap
from collections import defaultdict

import networkx as nx

from cs221_engine import MASTERY_THRESHOLD, build_nx_dag
from models import ConceptGraphExtraction


def _node_palette(prob: float, on_path: bool) -> tuple[str, str, str, str]:
    """Returns (fill, border, text_color, status_label) aligned with user action."""
    if on_path:
        return "#eff6ff", "#1d4ed8", "#1e3a8a", "In your plan"
    if prob >= MASTERY_THRESHOLD:
        return "#dcfce7", "#15803d", "#14532d", "Already know"
    return "#f8fafc", "#cbd5e1", "#334155", "Saved for later"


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
) -> tuple[str, int, int]:
    """Builds the SVG string plus natural (width, height) for either 'LR' or 'TB' orientation."""
    buckets: dict[int, list[str]] = defaultdict(list)
    for nid, depth in layers.items():
        buckets[depth].append(nid)

    # Barycenter ordering minimizes edge crossings across adjacent topological levels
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
    major_gap = 46 if orient == "LR" else 44
    minor_gap = 26 if orient == "LR" else 22
    pad_x, pad_y = 18, 22

    n_depths = max(len(buckets), 1)
    max_breadth = max((len(v) for v in buckets.values()), default=1)

    if orient == "LR":
        svg_w = max(840, pad_x * 2 + n_depths * node_w + (n_depths - 1) * major_gap)
        svg_h = max(260, pad_y * 2 + max_breadth * node_h + (max_breadth - 1) * minor_gap)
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
    for e in extraction.edges:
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
        reason_esc = html.escape(f"Why this comes first: {e.reason}")
        edge_svgs.append(
            f'<path d="M {sx:.1f} {sy:.1f} C {cx1:.1f} {cy1:.1f}, {cx2:.1f} {cy2:.1f}, {tx:.1f} {ty:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{width}" marker-end="{marker}" '
            f'opacity="{0.95 if on_path else 0.78}"><title>{reason_esc}</title></path>'
        )

    node_svgs = []
    for n in extraction.nodes:
        if n.id not in pos:
            continue
        x, y = pos[n.id]
        p = marginals.get(n.id, 0.5)
        pct = int(round(p * 100))
        on_path = n.id in path_set
        fill, border, ink, _ = _node_palette(p, on_path)
        stroke_w = "3.4" if on_path else "2.0"

        lines = textwrap.wrap(n.title, width=19)[:2]
        if len(lines) == 1:
            title_svg = (
                f'<text x="{x + 14:.1f}" y="{y + 39:.1f}" font-size="16.5" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
            )
        else:
            title_svg = (
                f'<text x="{x + 14:.1f}" y="{y + 30:.1f}" font-size="16" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
                f'<text x="{x + 14:.1f}" y="{y + 50:.1f}" font-size="16" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[1])}</text>'
            )

        step_badge = ""
        if on_path:
            step_badge = (
                f'<rect x="{x + node_w - 40:.1f}" y="{y - 11:.1f}" width="38" height="24" rx="12" '
                f'fill="#1d4ed8" />'
                f'<text x="{x + node_w - 21:.1f}" y="{y + 5:.1f}" text-anchor="middle" '
                f'font-size="13" font-weight="700" fill="#ffffff">#{step_of[n.id]}</text>'
            )

        bar_w = node_w - 28
        filled_w = max(5.0, bar_w * p)
        if p >= MASTERY_THRESHOLD:
            bar_color = "#15803d"
        elif on_path:
            bar_color = "#2563eb" if p >= 0.40 else "#d97706"
        else:
            bar_color = "#94a3b8"
        meta_txt = f"{pct}% familiar • {n.read_minutes} min"
        check_mark = "✓" if n.quote_verified else "!"

        node_svgs.append(
            f'<g class="node-card" data-id="{html.escape(n.id)}" style="cursor:pointer;">'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{node_w}" height="{node_h}" rx="12" '
            f'fill="{fill}" stroke="{border}" stroke-width="{stroke_w}" filter="url(#shadow-{suffix})" />'
            f'{title_svg}'
            f'<text x="{x + 14:.1f}" y="{y + 72:.1f}" font-size="13" font-weight="500" fill="{ink}" opacity="0.9">'
            f'{html.escape(meta_txt)}</text>'
            f'<text x="{x + node_w - 14:.1f}" y="{y + 72:.1f}" text-anchor="end" font-size="13" '
            f'font-weight="700" fill="{ink}" opacity="0.8">{check_mark}</text>'
            f'<rect x="{x + 14:.1f}" y="{y + 81:.1f}" width="{bar_w}" height="7" rx="3.5" '
            f'fill="#ffffff" opacity="0.85" />'
            f'<rect x="{x + 14:.1f}" y="{y + 81:.1f}" width="{filled_w:.1f}" height="7" rx="3.5" '
            f'fill="{bar_color}" />'
            f'{step_badge}'
            f'</g>'
        )

    svg_markup = (
        f'<svg class="dag-svg" data-nat-w="{svg_w}" data-nat-h="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}" preserveAspectRatio="xMidYMid meet" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f'<defs>'
        f'<filter id="shadow-{suffix}" x="-8%" y="-8%" width="116%" height="124%">'
        f'<feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.08" />'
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
    return svg_markup, svg_w, svg_h


def recommended_iframe_height(extraction: ConceptGraphExtraction) -> int:
    """Computes an uncluttered iframe height so large concept maps never get vertically crushed."""
    g = build_nx_dag(extraction)
    layers = _compute_layers(g)
    buckets: dict[int, int] = defaultdict(int)
    for depth in layers.values():
        buckets[depth] += 1
    max_rows = max(buckets.values(), default=1)
    est_svg_h = max(360, 44 + max_rows * 98 + max(max_rows - 1, 0) * 26)
    return min(760, max(580, est_svg_h + 235))


def render_concept_dag_html(
    extraction: ConceptGraphExtraction,
    marginals: dict[str, float],
    path_ids: list[str],
    height_px: int = 600,
    source_type: str = "text",
) -> str:
    """Returns a self-contained HTML + SVG interactive DAG with zoom, layout toggle, and quote inspector."""
    g = build_nx_dag(extraction)
    step_of = {nid: idx + 1 for idx, nid in enumerate(path_ids)}
    path_set = set(path_ids)
    layers = _compute_layers(g)
    node_title_by_id = {n.id: n.title for n in extraction.nodes}

    svg_lr, nat_w_lr, _ = _build_svg_markup(
        g, extraction, marginals, path_set, step_of, node_title_by_id, layers, orient="LR"
    )
    svg_tb, nat_w_tb, _ = _build_svg_markup(
        g, extraction, marginals, path_set, step_of, node_title_by_id, layers, orient="TB"
    )

    details_map: dict[str, dict] = {}
    for n in extraction.nodes:
        p = marginals.get(n.id, 0.5)
        pct = int(round(p * 100))
        on_path = n.id in path_set
        _, _, _, status = _node_palette(p, on_path)

        unmastered_parents = [
            node_title_by_id[p_id]
            for p_id in g.predecessors(n.id)
            if p_id in node_title_by_id and marginals.get(p_id, 0.5) < MASTERY_THRESHOLD
        ]
        later_note = ""
        if not on_path and p < MASTERY_THRESHOLD:
            if unmastered_parents:
                prereq_preview = ", ".join(unmastered_parents[:2])
                later_note = f"Builds on {prereq_preview}. Finish earlier steps or raise your time budget to unlock."
            else:
                later_note = "Outside your current time budget. Raise the time slider to include this step."

        details_map[n.id] = {
            "title": n.title,
            "location": n.source_location,
            "mastery": f"{pct}% familiar ({status})",
            "read_minutes": n.read_minutes,
            "summary": n.summary,
            "quote": n.source_quote,
            "verified": n.quote_verified,
            "step": step_of.get(n.id),
            "later_note": later_note,
        }

    details_json = json.dumps(details_map)
    default_id = path_ids[0] if path_ids else (extraction.nodes[0].id if extraction.nodes else "")
    is_video_js = "true" if source_type == "youtube" else "false"
    min_readable_w = min(nat_w_lr, 860)
    canvas_max_h = max(380, height_px - 175)

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: transparent; color: #0f172a; }}
    .wrap {{ border: 1px solid #cbd5e1; border-radius: 14px; background: #ffffff; overflow: hidden; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px 16px; font-size: 13px; color: #334155; padding: 10px 14px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; align-items: center; }}
    .dot {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }}
    .controls {{ margin-left: auto; display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
    .ctrl-btn {{ border: 1px solid #cbd5e1; background: #ffffff; color: #1e293b; border-radius: 7px; padding: 4px 10px; font-size: 12.5px; font-weight: 600; cursor: pointer; }}
    .ctrl-btn:hover {{ background: #f1f5f9; }}
    .ctrl-btn.active {{ background: #1d4ed8; color: #ffffff; border-color: #1d4ed8; }}
    .canvas {{ width: 100%; max-height: {canvas_max_h}px; padding: 12px 10px; overflow: auto; background: #ffffff; }}
    .dag-pane {{ display: none; }}
    .dag-pane.active {{ display: block; }}
    .dag-svg {{ height: auto; display: block; margin: 0 auto; }}
    .node-card:hover rect:first-child {{ filter: brightness(0.96); }}
    .node-card.active rect:first-child {{ stroke-dasharray: none; filter: drop-shadow(0 0 7px rgba(29,78,216,0.30)); }}
    .inspector {{ padding: 12px 16px; background: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 14px; line-height: 1.5; min-height: 92px; }}
    .ins-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 6px; }}
    .ins-title {{ font-weight: 700; font-size: 16px; color: #0f172a; }}
    .pill {{ font-size: 12px; font-weight: 600; padding: 3px 9px; border-radius: 999px; background: #e2e8f0; color: #1e293b; }}
    .pill-ok {{ background: #dcfce7; color: #166534; }}
    .pill-warn {{ background: #fef3c7; color: #92400e; }}
    .pill-path {{ background: #dbeafe; color: #1d4ed8; }}
    .ins-quote {{ color: #475569; font-style: italic; margin-top: 6px; font-size: 13.5px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="legend">
      <span><span class="dot" style="background:#eff6ff;border:2.5px solid #1d4ed8;"></span><b>#1, #2...</b> In your plan (focus here)</span>
      <span><span class="dot" style="background:#dcfce7;border:2px solid #15803d;"></span>Already know (skipped)</span>
      <span><span class="dot" style="background:#f8fafc;border:2px solid #94a3b8;"></span>Saved for later (outside budget)</span>
      <div class="controls">
        <button id="btn-orient" class="ctrl-btn" title="Switch between left-to-right and top-to-bottom view">Top-to-Bottom View</button>
        <button id="btn-zoom-out" class="ctrl-btn" title="Zoom out">&minus;</button>
        <button id="btn-fit" class="ctrl-btn" title="Fit whole map on screen">Fit</button>
        <button id="btn-readable" class="ctrl-btn active" title="Default large readable size">Large</button>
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
    const IS_VIDEO = {is_video_js};
    let currentOrient = "lr";
    let zoomMode = "large";  // "fit", "large", or "custom"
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
      const locLabel = IS_VIDEO ? `Video at ${{escHtml(d.location)}}` : `Quoted from ${{escHtml(d.location)}}`;
      const warnLabel = IS_VIDEO ? `Check video (${{escHtml(d.location)}})` : `Check source (${{escHtml(d.location)}})`;
      const qPill = d.verified
        ? `<span class="pill pill-ok">${{locLabel}}</span>`
        : `<span class="pill pill-warn">${{warnLabel}}</span>`;
      const laterLine = d.later_note
        ? `<div style="margin-top:4px;font-size:13px;color:#475569;">${{escHtml(d.later_note)}}</div>`
        : "";
      document.getElementById("inspector").innerHTML =
        `<div class="ins-head">` +
          `<span class="ins-title">${{escHtml(d.title)}}</span>` +
          stepPill +
          `<span class="pill">${{escHtml(d.mastery)}} &bull; ${{d.read_minutes}} min</span>` +
          qPill +
        `</div>` +
        `<div>${{escHtml(d.summary)}}</div>` +
        laterLine +
        `<div class="ins-quote">&ldquo;${{escHtml(d.quote)}}&rdquo;</div>`;
    }}

    function applySizing() {{
      const pane = document.getElementById("pane-" + currentOrient);
      const svg = pane.querySelector("svg");
      const natW = parseFloat(svg.getAttribute("data-nat-w")) || 980;
      document.getElementById("btn-fit").classList.toggle("active", zoomMode === "fit");
      document.getElementById("btn-readable").classList.toggle("active", zoomMode === "large");

      if (zoomMode === "fit") {{
        svg.style.width = "100%";
        svg.style.minWidth = "0px";
      }} else if (zoomMode === "large") {{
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
    applySizing();
    showNode({json.dumps(default_id)});
  </script>
</body>
</html>"""
