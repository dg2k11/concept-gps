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
    """Assigns each node to its longest-path topological column (left-to-right DAG layout)."""
    layers: dict[str, int] = {}
    for nid in nx.topological_sort(g):
        preds = list(g.predecessors(nid))
        layers[nid] = 0 if not preds else max(layers[p] + 1 for p in preds)
    return layers


def render_concept_dag_html(
    extraction: ConceptGraphExtraction,
    marginals: dict[str, float],
    path_ids: list[str],
    height_px: int = 470,
    source_type: str = "text",
) -> str:
    """Returns a self-contained HTML + SVG interactive hierarchical DAG with hover/click details."""
    g = build_nx_dag(extraction)
    step_of = {nid: idx + 1 for idx, nid in enumerate(path_ids)}
    path_set = set(path_ids)
    layers = _compute_layers(g)

    cols: dict[int, list[str]] = defaultdict(list)
    for nid, col in layers.items():
        cols[col].append(nid)

    # Order nodes within each column by average parent y-rank to minimize edge crossings
    y_rank: dict[str, float] = {}
    for col in sorted(cols.keys()):
        if col == 0:
            cols[col].sort(key=lambda nid: (nid not in path_set, -len(nx.descendants(g, nid))))
        else:
            def _barycenter(nid: str) -> tuple[float, int]:
                preds = [p for p in g.predecessors(nid) if p in y_rank]
                avg = sum(y_rank[p] for p in preds) / len(preds) if preds else 0.0
                return (avg, 0 if nid in path_set else 1)
            cols[col].sort(key=_barycenter)
        for idx, nid in enumerate(cols[col]):
            y_rank[nid] = float(idx)

    node_w, node_h = 174, 72
    col_gap, row_gap = 44, 22
    pad_x, pad_y = 18, 22

    n_cols = max(len(cols), 1)
    max_rows = max((len(v) for v in cols.values()), default=1)
    svg_w = max(760, pad_x * 2 + n_cols * node_w + (n_cols - 1) * col_gap)
    svg_h = max(230, pad_y * 2 + max_rows * node_h + (max_rows - 1) * row_gap)

    pos: dict[str, tuple[float, float]] = {}
    for col, nids in cols.items():
        col_h = len(nids) * node_h + (len(nids) - 1) * row_gap
        start_y = (svg_h - col_h) / 2.0
        x = pad_x + col * (node_w + col_gap)
        for idx, nid in enumerate(nids):
            y = start_y + idx * (node_h + row_gap)
            pos[nid] = (x, y)

    # Build curved Bezier edges
    edge_svgs = []
    for e in extraction.edges:
        if e.source not in pos or e.target not in pos:
            continue
        x1, y1 = pos[e.source]
        x2, y2 = pos[e.target]
        sx, sy = x1 + node_w, y1 + node_h / 2.0
        tx, ty = x2 - 4, y2 + node_h / 2.0
        cx1 = sx + (tx - sx) * 0.45
        cx2 = tx - (tx - sx) * 0.45
        on_path = e.source in path_set and e.target in path_set
        stroke = "#1d4ed8" if on_path else "#94a3b8"
        width = "2.8" if on_path else "1.6"
        marker = "url(#arrow-path)" if on_path else "url(#arrow-muted)"
        reason_esc = html.escape(f"Why this comes first: {e.reason}")
        edge_svgs.append(
            f'<path d="M {sx:.1f} {sy:.1f} C {cx1:.1f} {sy:.1f}, {cx2:.1f} {ty:.1f}, {tx:.1f} {ty:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{width}" marker-end="{marker}" '
            f'opacity="{0.95 if on_path else 0.78}"><title>{reason_esc}</title></path>'
        )

    # Build concept cards and JS metadata payload
    node_title_by_id = {n.id: n.title for n in extraction.nodes}
    node_svgs = []
    details_map: dict[str, dict] = {}
    for n in extraction.nodes:
        if n.id not in pos:
            continue
        x, y = pos[n.id]
        p = marginals.get(n.id, 0.5)
        pct = int(round(p * 100))
        on_path = n.id in path_set
        fill, border, ink, status = _node_palette(p, on_path)
        stroke_w = "3.2" if on_path else "1.8"

        lines = textwrap.wrap(n.title, width=18)[:2]
        if len(lines) == 1:
            title_svg = (
                f'<text x="{x + 12:.1f}" y="{y + 28:.1f}" font-size="13" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
            )
        else:
            title_svg = (
                f'<text x="{x + 12:.1f}" y="{y + 22:.1f}" font-size="12.5" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[0])}</text>'
                f'<text x="{x + 12:.1f}" y="{y + 37:.1f}" font-size="12.5" font-weight="700" '
                f'fill="{ink}">{html.escape(lines[1])}</text>'
            )

        step_badge = ""
        if on_path:
            step_badge = (
                f'<rect x="{x + node_w - 34:.1f}" y="{y - 10:.1f}" width="32" height="20" rx="10" '
                f'fill="#1d4ed8" />'
                f'<text x="{x + node_w - 18:.1f}" y="{y + 4:.1f}" text-anchor="middle" '
                f'font-size="11" font-weight="700" fill="#ffffff">#{step_of[n.id]}</text>'
            )

        # Mini progress bar at bottom of node
        bar_w = node_w - 24
        filled_w = max(4.0, bar_w * p)
        if p >= MASTERY_THRESHOLD:
            bar_color = "#15803d"
        elif on_path:
            bar_color = "#2563eb" if p >= 0.40 else "#d97706"
        else:
            bar_color = "#94a3b8"
        meta_txt = f"{pct}% familiar • {n.read_minutes} min"
        check_mark = "✓" if n.quote_verified else "!"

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

        node_svgs.append(
            f'<g class="node-card" data-id="{html.escape(n.id)}" style="cursor:pointer;">'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{node_w}" height="{node_h}" rx="11" '
            f'fill="{fill}" stroke="{border}" stroke-width="{stroke_w}" filter="url(#shadow)" />'
            f'{title_svg}'
            f'<text x="{x + 12:.1f}" y="{y + 54:.1f}" font-size="11" fill="{ink}" opacity="0.85">'
            f'{html.escape(meta_txt)}</text>'
            f'<text x="{x + node_w - 12:.1f}" y="{y + 54:.1f}" text-anchor="end" font-size="11" '
            f'font-weight="700" fill="{ink}" opacity="0.75">{check_mark}</text>'
            f'<rect x="{x + 12:.1f}" y="{y + 61:.1f}" width="{bar_w}" height="5" rx="2.5" '
            f'fill="#ffffff" opacity="0.75" />'
            f'<rect x="{x + 12:.1f}" y="{y + 61:.1f}" width="{filled_w:.1f}" height="5" rx="2.5" '
            f'fill="{bar_color}" />'
            f'{step_badge}'
            f'</g>'
        )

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
    canvas_h = max(290, height_px - 135)
    is_video_js = "true" if source_type == "youtube" else "false"

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: transparent; color: #0f172a; }}
    .wrap {{ border: 1px solid #e2e8f0; border-radius: 12px; background: #ffffff; overflow: hidden; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: #334155; padding: 9px 14px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; align-items: center; }}
    .dot {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 5px; vertical-align: middle; }}
    .canvas {{ width: 100%; padding: 8px 6px; overflow: auto; background: #ffffff; }}
    svg {{ width: 100%; height: auto; display: block; max-height: {canvas_h}px; }}
    .node-card:hover rect:first-child {{ filter: brightness(0.96); }}
    .node-card.active rect:first-child {{ stroke-dasharray: none; filter: drop-shadow(0 0 6px rgba(29,78,216,0.28)); }}
    .inspector {{ padding: 10px 14px; background: #f8fafc; border-top: 1px solid #e2e8f0; font-size: 13px; line-height: 1.45; min-height: 82px; }}
    .ins-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 4px; }}
    .ins-title {{ font-weight: 700; font-size: 14px; color: #0f172a; }}
    .pill {{ font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; background: #e2e8f0; color: #1e293b; }}
    .pill-ok {{ background: #dcfce7; color: #166534; }}
    .pill-warn {{ background: #fef3c7; color: #92400e; }}
    .pill-path {{ background: #dbeafe; color: #1d4ed8; }}
    .ins-quote {{ color: #475569; font-style: italic; margin-top: 4px; font-size: 12.5px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="legend">
      <span><span class="dot" style="background:#eff6ff;border:2.5px solid #1d4ed8;"></span><b>#1, #2...</b> In your plan (focus here)</span>
      <span><span class="dot" style="background:#dcfce7;border:2px solid #15803d;"></span>Already know (skipped)</span>
      <span><span class="dot" style="background:#f8fafc;border:2px solid #94a3b8;"></span>Saved for later (outside budget)</span>
      <span style="margin-left:auto;color:#64748b;">Hover or click any box for takeaway &amp; source</span>
    </div>
    <div class="canvas">
      <svg viewBox="0 0 {svg_w} {svg_h}" preserveAspectRatio="xMidYMid meet" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <filter id="shadow" x="-8%" y="-8%" width="116%" height="124%">
            <feDropShadow dx="0" dy="2" stdDeviation="2.5" flood-color="#0f172a" flood-opacity="0.08" />
          </filter>
          <marker id="arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#94a3b8" />
          </marker>
          <marker id="arrow-path" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#1d4ed8" />
          </marker>
        </defs>
        {"".join(edge_svgs)}
        {"".join(node_svgs)}
      </svg>
    </div>
    <div id="inspector" class="inspector"></div>
  </div>
  <script>
    const DETAILS = {details_json};
    const IS_VIDEO = {is_video_js};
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
        ? `<div style="margin-top:4px;font-size:12px;color:#475569;">${{escHtml(d.later_note)}}</div>`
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
    document.querySelectorAll(".node-card").forEach(el => {{
      const id = el.getAttribute("data-id");
      el.addEventListener("mouseenter", () => showNode(id));
      el.addEventListener("click", () => showNode(id));
    }});
    showNode({json.dumps(default_id)});
  </script>
</body>
</html>"""
