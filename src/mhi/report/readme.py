"""Generate README.md and docs/charts/*.svg from results/. Edit docs/README.template.md, never README.md."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ORDER = ["monocular", "naive_dlt", "robust", "full_no_filter", "full", "full_rules"]
SHORT = {
    "monocular": "One camera, 2D",
    "naive_dlt": "Plain triangulation",
    "robust": "Robust triangulation",
    "full_no_filter": "+ skeleton, no filter",
    "full": "Full tracker",
    "full_rules": "Full tracker, rules",
}
LEAD = "full"
INK, MUTED, HI, BASE, RULE = "#14181c", "#5b6570", "#0b6e69", "#c5cdd3", "#e1e6ea"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _svg(w: int, h: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{_esc(title)}" '
        f'font-family="Inter, Helvetica, Arial, sans-serif"><rect width="{w}" height="{h}" fill="#ffffff"/>{body}</svg>\n'
    )


def bars(rows: list[tuple[str, float, bool]], title: str, fmt, w=720, x0=200, maxv=None) -> str:
    h = 46 + 30 * len(rows)
    maxv = maxv or max(abs(v) for _, v, _ in rows) * 1.15 or 1
    body = f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">{_esc(title)}</text>'
    for k, (label, v, hi) in enumerate(rows):
        y = 44 + 30 * k
        bw = (w - x0 - 90) * max(v, 0) / maxv
        body += f'<text x="{x0 - 10}" y="{y + 15}" font-size="13" text-anchor="end" fill="{INK if hi else MUTED}" font-weight="{600 if hi else 400}">{_esc(label)}</text>'
        body += f'<rect x="{x0}" y="{y + 3}" width="{max(bw, 1):.1f}" height="18" rx="3" fill="{HI if hi else BASE}"/>'
        body += f'<text x="{x0 + bw + 8:.1f}" y="{y + 16}" font-size="13" fill="{INK}">{fmt(v)}</text>'
    return _svg(w, h, body, title)


def grouped(groups: list[str], series: list[tuple[str, list[float], bool]], title: str, w=720, h=300) -> str:
    """F1 per gesture, a few designs side by side."""
    x0, y0, x1, y1 = 60, 64, w - 20, h - 40
    body = f'<text x="16" y="26" font-size="15" font-weight="600" fill="{INK}">{_esc(title)}</text>'
    for k in range(6):
        v = k / 5
        y = y1 - (y1 - y0) * v
        body += f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{RULE}"/>'
        body += f'<text x="{x0 - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{v:.1f}</text>'
    gw = (x1 - x0) / len(groups)
    bw = (gw - 24) / len(series)
    shades = [BASE, "#8fa3b0", HI]
    for si, (label, vals, _) in enumerate(series):
        colour = shades[min(si, len(shades) - 1)]
        body += f'<rect x="{x0 + 160 * si}" y="38" width="12" height="12" rx="2" fill="{colour}"/>'
        body += f'<text x="{x0 + 160 * si + 18}" y="48" font-size="12" fill="{INK}">{_esc(label)}</text>'
        for gi, v in enumerate(vals):
            x = x0 + gi * gw + 12 + si * bw
            bh = (y1 - y0) * v
            body += f'<rect x="{x:.1f}" y="{y1 - bh:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" rx="2" fill="{colour}"/>'
    for gi, g in enumerate(groups):
        body += f'<text x="{x0 + gi * gw + gw / 2:.1f}" y="{y1 + 20}" font-size="13" text-anchor="middle" fill="{INK}">{_esc(g)}</text>'
    return _svg(w, h, body, title)


def render(root: Path) -> None:
    res = root / "results"
    split = "heldout" if (res / "heldout.json").exists() else "dev"
    r = json.loads((res / f"{split}.json").read_text())
    cl = json.loads((res / f"claims-{split}.json").read_text()) if (res / f"claims-{split}.json").exists() else None
    bench = json.loads((res / "bench.json").read_text()) if (res / "bench.json").exists() else None
    world = yaml.safe_load((root / "configs/world.yml").read_text())
    platform = yaml.safe_load((root / "configs/platform.yml").read_text())
    D, C, X = r["designs"], r["compare"], r["derived"]
    L, M = D[LEAD], D["monocular"]
    charts = root / "docs/charts"
    charts.mkdir(parents=True, exist_ok=True)

    (charts / "f1.svg").write_text(bars([(SHORT[k], D[k]["macro_f1"], k == LEAD) for k in ORDER], "Gesture recognition, macro F1 over pinch, tap, grab and swipe", lambda v: f"{v:.2f}", maxv=1.0))
    (charts / "false.svg").write_text(bars([(SHORT[k], D[k]["false_per_min"], k == LEAD) for k in ORDER], "False gestures a minute (any kind)", lambda v: f"{v:.2f}"))
    track = [k for k in ORDER if "mpjpe_mm" in D[k] and k != "full_rules"]
    (charts / "error.svg").write_text(bars([(SHORT[k], D[k]["mpjpe_mm"], k == LEAD) for k in track], "Mean 3D joint error (mm)", lambda v: f"{v:.1f} mm"))
    gest = ["pinch", "tap", "grab", "swipe"]
    (charts / "per_class.svg").write_text(
        grouped(
            gest,
            [(SHORT[k], [D[k]["per_class"][g]["f1"] for g in gest], k == LEAD) for k in ("monocular", "full_rules", LEAD)],
            "F1 per gesture",
        )
    )

    def row(k: str) -> str:
        x = D[k]
        three = f"{x['mpjpe_mm']:.1f} | {x['p95_mm']:.1f} | {100 * x['availability']:.1f}% | {x['tip_jitter_mm']:.1f}" if "mpjpe_mm" in x else "– | – | – | –"
        name = f"**{platform['designs'][k]['label']}**" if k == LEAD else platform["designs"][k]["label"]
        lat = f"{x['pinch_latency_ms']:.0f}" if x["pinch_latency_ms"] is not None else "–"
        return (
            f"| {name} | {x['macro_f1']:.3f} | {x['per_class']['pinch']['f1']:.2f} | {x['false_per_min']:.2f} | {x['false_pinch_per_min']:.2f} | "
            f"{100 * x['near_pinch_triggered']:.0f}% | {lat} | {three} |"
        )

    table = "\n".join(row(k) for k in ORDER)
    cmp_rows = "\n".join(
        f"| {platform['designs'][k]['label']} | {C[f'{LEAD}_vs_{k}']['macro_f1_gain']:+.3f} | {C[f'{LEAD}_vs_{k}']['users_better']} of {C[f'{LEAD}_vs_{k}']['users']} |"
        for k in ORDER
        if k != LEAD
    )
    claims_md = "\n".join(f"- {'✅' if x['holds'] else '❌'} **{x['id']}**: {x['text']}" for x in cl["claims"]) if cl else "Not evaluated yet."
    notes = "\n".join(f"- **{platform['designs'][k]['label']}**: {platform['designs'][k]['note']}" for k in ORDER)
    vals = {
        "split": "held-out" if split == "heldout" else "dev",
        "seed": r["seed"],
        "users": r["users"],
        "sessions": r["sessions"],
        "minutes": f"{r['minutes']:.0f}",
        "gestures": sum(r["gestures"].values()),
        "gesture_mix": ", ".join(f"{v} {k}" for k, v in r["gestures"].items()),
        "lighting": ", ".join(f"{v} {k}" for k, v in sorted(r["lighting"].items())),
        "train_users": world["users"]["train"],
        "table": table,
        "cmp_table": cmp_rows,
        "claims": claims_md,
        "designs": notes,
        "held": f"{cl['held']} of {cl['total']}" if cl else "–",
        "f1_l": f"{L['macro_f1']:.2f}",
        "f1_m": f"{M['macro_f1']:.2f}",
        "f1_r": f"{D['full_rules']['macro_f1']:.2f}",
        "fp_l": f"{L['false_per_min']:.2f}",
        "fpinch_l": f"{L['false_pinch_per_min']:.2f}",
        "fpinch_m": f"{M['false_pinch_per_min']:.2f}",
        "pinch_l": f"{L['per_class']['pinch']['f1']:.2f}",
        "pinch_m": f"{M['per_class']['pinch']['f1']:.2f}",
        "lat_l": f"{L['pinch_latency_ms']:.0f}",
        "mpjpe_l": f"{L['mpjpe_mm']:.1f}",
        "p95_l": f"{L['p95_mm']:.1f}",
        "mpjpe_n": f"{D['naive_dlt']['mpjpe_mm']:.1f}",
        "p95_n": f"{D['naive_dlt']['p95_mm']:.1f}",
        "p95_r": f"{D['robust']['p95_mm']:.1f}",
        "avail_r": f"{100 * D['robust']['availability']:.0f}%",
        "avail_s": f"{100 * D['full_no_filter']['availability']:.0f}%",
        "jit_s": f"{D['full_no_filter']['tip_jitter_mm']:.1f}",
        "jit_l": f"{L['tip_jitter_mm']:.1f}",
        "near_l": f"{100 * L['near_pinch_triggered']:.0f}%",
        "near_r": f"{100 * D['full_rules']['near_pinch_triggered']:.0f}%",
        "tap_r": f"{D['robust']['per_class']['tap']['f1']:.2f}",
        "users_m": C[f"{LEAD}_vs_monocular"]["users_better"],
        "bench": f"{bench['us_per_frame_median']:.0f} µs" if bench else "–",
        "fps": world["fps"],
        "seconds": r["seconds"],
    }
    text = (root / "docs/README.template.md").read_text()
    for k, v in vals.items():
        text = text.replace("{{" + k + "}}", str(v))
    (root / "README.md").write_text(text)
