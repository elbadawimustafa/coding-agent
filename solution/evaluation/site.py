"""Render results/history.jsonl as a static page for GitHub Pages."""

import html
import json
from pathlib import Path

STATUS_LABEL = {
    "resolved": "Resolved",
    "unresolved": "Unresolved",
    "empty_patch": "Empty patch",
    "error": "Error",
    "incomplete": "Incomplete",
}

STYLE = """
:root{--bg:#fbfaf8;--fg:#1d1d1b;--muted:#6b6a66;--line:#e4e2dc;--card:#fff;
--accent:#2f6fdb;--ok:#1f8a4c;--bad:#c2410c;--warn:#a16207;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe6;--muted:#9c9a92;
--line:#2c2b28;--card:#1c1c1a;--accent:#7aa7ff;--ok:#4ade80;--bad:#fb923c;--warn:#facc15;
color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;padding:0 16px}
main{max-width:980px;margin:0 auto;padding-block:48px 64px}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}
h2{font-size:17px;margin:40px 0 12px}
.sub{color:var(--muted);margin:0 0 28px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
.tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}
.chart{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;
overflow-x:auto}
.chart svg{display:block;width:100%;height:auto;min-width:420px}
.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-size:12px;color:var(--muted);font-weight:500;text-transform:uppercase;letter-spacing:.05em}
tr:last-child td{border-bottom:0}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;
border:1px solid currentColor}
.resolved{color:var(--ok)}.unresolved,.error{color:var(--bad)}
.empty_patch,.incomplete{color:var(--warn)}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;
margin-bottom:10px}
summary{cursor:pointer;padding:12px 16px}
details .wrap{border:0;border-top:1px solid var(--line);border-radius:0 0 10px 10px}
.muted{color:var(--muted)}
"""


def _e(value) -> str:
    return html.escape("" if value is None else str(value))


def _chart(history: list[dict]) -> str:
    if not history:
        return "<p class='muted'>No runs yet.</p>"
    w, h, pad_l, pad_r, pad_t, pad_b = 900, 240, 44, 16, 16, 36
    n = len(history)
    step = (w - pad_l - pad_r) / max(n - 1, 1)
    xs = [pad_l + (i * step if n > 1 else (w - pad_l - pad_r) / 2) for i in range(n)]
    ys = [pad_t + (1 - r["resolve_rate"]) * (h - pad_t - pad_b) for r in history]
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Resolve rate per run">']
    for frac in (0, .25, .5, .75, 1):
        y = pad_t + (1 - frac) * (h - pad_t - pad_b)
        parts.append(f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'stroke="var(--line)"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
                     f'font-size="11" fill="var(--muted)">{int(frac * 100)}%</text>')
    if n > 1:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="var(--accent)" '
                     f'stroke-width="2"/>')
    for x, y, r in zip(xs, ys, history):
        tip = f'{r["run_id"]}: {r["resolved"]}/{r["submitted"]} ({r["resolve_rate"]:.0%})'
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="var(--accent)">'
                     f'<title>{_e(tip)}</title></circle>')
    label_every = max(1, n // 8)
    for i, (x, r) in enumerate(zip(xs, history)):
        if i % label_every == 0 or i == n - 1:
            parts.append(f'<text x="{x:.1f}" y="{h - 12}" text-anchor="middle" '
                         f'font-size="11" fill="var(--muted)">{_e(r["timestamp"][:10])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _tiles(latest: dict | None) -> str:
    if not latest:
        return ""
    items = [
        ("Resolve rate", f'{latest["resolve_rate"]:.0%}'),
        ("Resolved", f'{latest["resolved"]} / {latest["submitted"]}'),
        ("Empty patches", latest["empty_patch"]),
        ("Errors", latest["error"]),
    ]
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="k">{_e(k)}</div><div class="v">{_e(v)}</div></div>'
        for k, v in items
    ) + "</div>"


def _runs_table(history: list[dict]) -> str:
    rows = []
    for r in reversed(history):
        commit = _e(r["commit"]) + ("<span class='muted'>+dirty</span>" if r.get("dirty") else "")
        rows.append(
            f"<tr><td><code>{_e(r['run_id'])}</code></td><td>{_e(r['timestamp'][:16])}</td>"
            f"<td><code>{commit}</code></td><td><code>{_e(r['model'])}</code></td>"
            f"<td>{r['resolved']} / {r['submitted']}</td><td>{r['resolve_rate']:.0%}</td>"
            f"<td>{_e(r.get('notes'))}</td></tr>"
        )
    return (
        '<div class="wrap"><table><thead><tr><th>Run</th><th>Date (UTC)</th><th>Commit</th>'
        "<th>Model</th><th>Resolved</th><th>Rate</th><th>Notes</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table></div>"
    )


def _run_details(history: list[dict]) -> str:
    blocks = []
    for i, r in enumerate(reversed(history)):
        rows = "".join(
            f"<tr><td><code>{_e(inst['instance_id'])}</code></td>"
            f"<td><span class='pill {inst['status']}'>{STATUS_LABEL.get(inst['status'], inst['status'])}</span></td>"
            f"<td>{_e(inst.get('iterations'))}</td><td>{_e(inst.get('tool_calls'))}</td>"
            f"<td>{_e(inst.get('duration_s'))}</td><td>{_e(inst.get('patch_lines'))}</td>"
            f"<td>{_e(inst.get('error'))}</td></tr>"
            for inst in r["instances"]
        )
        blocks.append(
            f"<details{' open' if i == 0 else ''}><summary><code>{_e(r['run_id'])}</code> "
            f"<span class='muted'>· {r['resolved']}/{r['submitted']} resolved · "
            f"{_e(r['dataset'])} ({_e(r['split'])})</span></summary>"
            '<div class="wrap"><table><thead><tr><th>Instance</th><th>Status</th>'
            "<th>Iterations</th><th>Tool calls</th><th>Seconds</th><th>Patch lines</th>"
            f"<th>Error</th></tr></thead><tbody>{rows}</tbody></table></div></details>"
        )
    return "".join(blocks)


def build_site(history: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = history[-1] if history else None
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>spec-agent · SWE-bench results</title>
<style>{STYLE}</style></head>
<body><main>
<h1>spec-agent on SWE-bench</h1>
<p class="sub">{len(history)} recorded run{'s' if len(history) != 1 else ''}.
Latest: <code>{_e(latest['run_id']) if latest else '—'}</code></p>
{_tiles(latest)}
<h2>Resolve rate over time</h2>
<div class="chart">{_chart(history)}</div>
<h2>Runs</h2>
{_runs_table(history)}
<h2>Instances per run</h2>
{_run_details(history)}
<script type="application/json" id="history">{json.dumps(history).replace("</", "<\\/")}</script>
</main></body></html>
"""
    (out_dir / "index.html").write_text(page)
    (out_dir / ".nojekyll").write_text("")
    return out_dir / "index.html"
