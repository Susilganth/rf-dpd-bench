"""Dependency-free dark-theme SVG plot generator for RF DPD benchmark figures."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Sequence


BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"

PALETTE = {
    "ideal": "#58a6ff",
    "no_dpd": "#f85149",
    "memoryless": "#f78166",
    "mp": "#d29922",
    "gmp5": "#3fb950",
    "gmp7": "#a371f7",
    "limit": "#ff7b72",
    "limit2": "#79c0ff",
}


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Inter, Segoe UI, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="{BG}" rx="12"/>',
        f'<text x="36" y="34" fill="{TEXT}" font-size="18" font-weight="700">{escape(title)}</text>',
        f'<text x="36" y="54" fill="{MUTED}" font-size="12">{escape(subtitle)}</text>',
    ]


def _polyline(points: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def write_line_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    x_vals: Sequence[float],
    series: Sequence[dict],
    y_min: float,
    y_max: float,
    y_ticks: Sequence[float],
    x_ticks: Sequence[tuple[float, str]] | None = None,
    hlines: Sequence[dict] | None = None,
    width: int = 840,
    height: int = 450,
    legend_pos: str = "top-right",
) -> None:
    """Render a clean multi-series line chart as standalone SVG."""
    ml, mr, mt, mb = 74, 34, 82, 62
    pw = width - ml - mr
    ph = height - mt - mb

    x_min, x_max = min(x_vals), max(x_vals)
    x_span = max(x_max - x_min, 1e-9)
    y_span = max(y_max - y_min, 1e-9)

    def sx(x: float) -> float:
        return ml + ((x - x_min) / x_span) * pw

    def sy(y: float) -> float:
        yc = max(y_min, min(y_max, y))
        return mt + ph - ((yc - y_min) / y_span) * ph

    lines = _svg_header(width, height, title, subtitle)
    lines.append(
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{PANEL}" stroke="{GRID}" stroke-width="1"/>'
    )

    for yt in y_ticks:
        yy = sy(yt)
        lines.append(
            f'<line x1="{ml}" y1="{yy:.2f}" x2="{ml + pw}" y2="{yy:.2f}" stroke="{GRID}" stroke-dasharray="4 4" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{ml - 10}" y="{yy + 4:.2f}" fill="{MUTED}" font-size="11" text-anchor="end">{yt:g}</text>'
        )

    if x_ticks is None:
        x_ticks = [(x, f"{x:g}") for x in x_vals]
    for xv, lbl in x_ticks:
        xx = sx(xv)
        lines.append(
            f'<line x1="{xx:.2f}" y1="{mt}" x2="{xx:.2f}" y2="{mt + ph}" stroke="{GRID}" stroke-dasharray="3 6" stroke-width="0.8"/>'
        )
        lines.append(
            f'<text x="{xx:.2f}" y="{mt + ph + 20}" fill="{MUTED}" font-size="11" text-anchor="middle">{escape(lbl)}</text>'
        )

    if hlines:
        for hl in hlines:
            yy = sy(hl["y"])
            lines.append(
                f'<line x1="{ml}" y1="{yy:.2f}" x2="{ml + pw}" y2="{yy:.2f}" '
                f'stroke="{hl["color"]}" stroke-dasharray="6 4" stroke-width="1.6"/>'
            )
            lines.append(
                f'<text x="{ml + 8}" y="{yy - 6:.2f}" fill="{hl["color"]}" font-size="10.5" font-weight="600">{escape(hl["label"])}</text>'
            )

    lines.append(
        f'<text x="{ml + pw / 2:.1f}" y="{height - 18}" fill="{TEXT}" font-size="12" font-weight="600" text-anchor="middle">{escape(x_label)}</text>'
    )
    lines.append(
        f'<text x="22" y="{mt + ph / 2:.1f}" fill="{TEXT}" font-size="12" font-weight="600" text-anchor="middle" '
        f'transform="rotate(-90 22 {mt + ph / 2:.1f})">{escape(y_label)}</text>'
    )

    for s in series:
        pts = [(sx(x), sy(y)) for x, y in zip(s.get("x", x_vals), s["y"])]
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        sw = s.get("width", 2.2)
        lines.append(
            f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{sw}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash} points="{_polyline(pts)}"/>'
        )
        if s.get("markers", True):
            for px, py in pts:
                lines.append(
                    f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.8" fill="{s["color"]}" stroke="{BG}" stroke-width="1.2"/>'
                )

    leg_w = max(len(s["label"]) for s in series) * 7.0 + 48
    leg_h = len(series) * 20 + 14
    if legend_pos == "bottom-right":
        lx, ly = ml + pw - leg_w - 12, mt + ph - leg_h - 12
    elif legend_pos == "bottom-left":
        lx, ly = ml + 12, mt + ph - leg_h - 12
    elif legend_pos == "top-left":
        lx, ly = ml + 12, mt + 12
    else:
        lx, ly = ml + pw - leg_w - 12, mt + 12

    lines.append(
        f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{leg_w:.1f}" height="{leg_h:.1f}" '
        f'fill="{BG}" fill-opacity="0.90" stroke="{GRID}" stroke-width="1" rx="6"/>'
    )
    for idx, s in enumerate(series):
        yy = ly + 18 + idx * 20
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        lines.append(
            f'<line x1="{lx + 10:.1f}" y1="{yy - 4:.1f}" x2="{lx + 30:.1f}" y2="{yy - 4:.1f}" '
            f'stroke="{s["color"]}" stroke-width="2.6"{dash}/>'
        )
        lines.append(
            f'<text x="{lx + 38:.1f}" y="{yy:.1f}" fill="{TEXT}" font-size="11">{escape(s["label"])}</text>'
        )

    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_dual_bar_chart(
    path: Path,
    *,
    title: str,
    subtitle: str,
    categories: Sequence[str],
    left_label: str,
    left_vals: Sequence[float],
    left_color: str,
    left_limit: tuple[float, str] | None,
    right_label: str,
    right_vals: Sequence[float],
    right_color: str,
    right_limit: tuple[float, str] | None,
    width: int = 860,
    height: int = 430,
) -> None:
    """Side-by-side two-panel bar chart (e.g., ACLR dBc & EVM %) for clean readability."""
    lines = _svg_header(width, height, title, subtitle)
    gap = 64
    ml, mr, mt, mb = 64, 24, 88, 68
    pw = (width - ml - mr - gap) / 2.0
    ph = height - mt - mb

    panels = [
        (ml, left_label, left_vals, left_color, left_limit, True),
        (ml + pw + gap, right_label, right_vals, right_color, right_limit, False),
    ]
    for px0, p_label, vals, color, lim, is_neg_db in panels:
        lines.append(
            f'<rect x="{px0:.1f}" y="{mt}" width="{pw:.1f}" height="{ph}" fill="{PANEL}" stroke="{GRID}" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{px0 + pw / 2:.1f}" y="{mt - 12}" fill="{TEXT}" font-size="12.5" font-weight="600" text-anchor="middle">{escape(p_label)}</text>'
        )

        if is_neg_db:
            y_min = min(-65.0, min(vals) - 5.0)
            y_max = 0.0
            ticks = list(range(int(round(y_min / 10.0) * 10), 1, 10))
        else:
            y_min = 0.0
            y_max = max(12.0, max(vals) * 1.18)
            step = 2.0 if y_max <= 16.0 else 5.0
            ticks = [t for t in [i * step for i in range(int(y_max / step) + 2)] if t <= y_max + 0.01]

        def sy(y: float, _ym: float = y_min, _yx: float = y_max) -> float:
            yc = max(_ym, min(_yx, y))
            return mt + ph - ((yc - _ym) / max(_yx - _ym, 1e-9)) * ph

        for yt in ticks:
            yy = sy(yt)
            lines.append(
                f'<line x1="{px0:.1f}" y1="{yy:.2f}" x2="{px0 + pw:.1f}" y2="{yy:.2f}" stroke="{GRID}" stroke-dasharray="4 4" stroke-width="1"/>'
            )
            lines.append(
                f'<text x="{px0 - 8:.1f}" y="{yy + 4:.2f}" fill="{MUTED}" font-size="10.5" text-anchor="end">{yt:g}</text>'
            )

        if lim is not None:
            ly_val, ly_txt = lim
            yy = sy(ly_val)
            lines.append(
                f'<line x1="{px0:.1f}" y1="{yy:.2f}" x2="{px0 + pw:.1f}" y2="{yy:.2f}" '
                f'stroke="{PALETTE["limit"]}" stroke-dasharray="6 4" stroke-width="1.6"/>'
            )
            lines.append(
                f'<text x="{px0 + pw - 6:.1f}" y="{yy - 6:.2f}" fill="{PALETTE["limit"]}" font-size="10" font-weight="600" text-anchor="end">{escape(ly_txt)}</text>'
            )

        slot_w = pw / len(categories)
        bw = slot_w * 0.62
        for ci, (cat, v) in enumerate(zip(categories, vals)):
            cx = px0 + (ci + 0.5) * slot_w
            bx = cx - bw / 2.0
            if is_neg_db:
                # Draw bar upward from y_min down? No: ACLR bars grow downward from 0 dBc
                y_top = sy(0.0)
                y_bot = sy(v)
                by, bh = y_top, max(y_bot - y_top, 1.0)
                lbl_y = y_bot + 13
            else:
                y_bot = sy(0.0)
                y_top = sy(v)
                by, bh = y_top, max(y_bot - y_top, 1.0)
                lbl_y = y_top - 5
            lines.append(
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="{color}" rx="2"/>'
            )
            lines.append(
                f'<text x="{cx:.2f}" y="{lbl_y:.2f}" fill="{TEXT}" font-size="9.5" text-anchor="middle">{v:.1f}</text>'
            )
            # Short multi-line category labels
            lines.append(
                f'<text x="{cx:.2f}" y="{mt + ph + 18:.2f}" fill="{MUTED}" font-size="10" text-anchor="middle">{escape(cat)}</text>'
            )

    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
