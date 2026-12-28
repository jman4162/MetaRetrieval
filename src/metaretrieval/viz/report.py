"""One result as a self-contained HTML page: no server, no network, no plotting library."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.ticker import MaxNLocator

from metaretrieval.conventions import ComplexArray, FloatArray
from metaretrieval.result import Candidate, RetrievalResult
from metaretrieval.viz import panels as p
from metaretrieval.viz.style import CONTEXT, GRID, INK, MUTED, ROLES, SURFACE, VERDICTS, Look

WIDTH, HEIGHT = 480.0, 236.0
LEFT, RIGHT, TOP, BOTTOM = 52.0, 470.0, 8.0, 196.0
MAX_ROWS = 400  # longest table; the page says so when it leaves points out


def write_report(result: RetrievalResult, path: str | Path, title: str = "") -> Path:
    """Write the page and return its path."""
    out = Path(path)
    out.write_text(render(result, title), encoding="utf-8")
    return out


def render(result: RetrievalResult, title: str = "") -> str:
    """Return the page as text."""
    page = _Page(result)
    material = p.material(result)
    model = None if result.chosen is None else result.refit()
    spread = p.scattering(result.sparams, model)
    branches = p.branch_map(result)
    heading = title or f"Effective material of a {result.thickness * 1e3:.4g} mm sample"
    mark = VERDICTS[result.verdict]
    note = (
        "No branch was chosen, so the three likeliest candidates are drawn."
        if result.chosen is None
        else f"Shaded: ±{p.BAND_STDS:g} standard deviations."
        if result.has_uncertainty
        else "No input error was given, so there are no uncertainty bands."
    )
    body = [
        "<header><div>",
        f"<h1>{escape(heading)}</h1>",
        f'<p class="muted">{escape(result.sparams.source or "No source given")}</p>',
        '</div><button id="theme" type="button" hidden></button></header>',
        (
            f'<div class="verdict">{_icon(mark.icon, mark.color)}<div>'
            f"<strong>{escape(mark.label.capitalize())}</strong>"
            f"<p>{escape(result.verdict.meaning)}</p></div></div>"
        ),
        _facts(result),
        "<h2>Findings</h2>",
        page.findings(),
        "<h2>Effective material</h2>",
        f'<p class="muted">{escape(note)} {escape(page.hatching())}</p>',
        page.legend([q for line in material for q in line]),
        page.grid([q for line in material for q in line]),
        "<h2>Phase branches</h2>",
        f"<p>{escape(result.branch_reason)}</p>",
        page.legend([branches], skip=("other",)),
        '<div class="grid">'
        + page.plot(branches, ends=result.candidates)
        + _candidates(result)
        + "</div>",
        "<h2>S-parameters</h2>",
        '<p class="muted">The refit is the slab made of the material above.</p>' if model else "",
        *(
            page.legend([line[j] for line in spread]) + page.grid([line[j] for line in spread])
            for j in range(2)
        ),
        page.table(),
        '<div class="tip" role="status"></div>',
    ]
    here = files("metaretrieval.viz")
    css, script = (here.joinpath(f"report.{kind}").read_text("utf-8") for kind in ("css", "js"))
    return "\n".join(
        [
            '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">',
            (
                '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
                "style-src 'unsafe-inline'; script-src 'unsafe-inline'\">"
            ),
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{escape(heading)}</title>",
            f"<style>\n{_colors()}\n{css}</style>\n</head>\n<body>\n<main>",
            *body,
            "</main>",
            f'<script type="application/json" id="data">{page.data()}</script>',
            f"<script>\n{script}</script>\n</body>\n</html>\n",
        ]
    )


class _Page:
    """Draws panels and collects the numbers behind them for the hover readout."""

    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.scale, self.unit = p.unit(result.frequency)
        self.x = result.frequency / self.scale
        self.bad = p.flagged(result)
        self.panels: list[p.Panel] = []

    def _to_x(self, x: FloatArray | float) -> Any:
        low, high = self.x[0], self.x[-1]
        return LEFT + (x - low) / (high - low) * (RIGHT - LEFT)

    def hatching(self) -> str:
        """Say what the hatched ranges mean, if there are any."""
        if not self.bad:
            return ""
        names = {VERDICTS[v].label: None for v in self.result.verdicts if v not in p.USABLE}
        return f"Hatched: {', '.join(names)}."

    def _range(self, low: float, high: float) -> str:
        """Frequencies with enough digits to tell the two ends apart."""
        for digits in range(4, 9):
            a, b = (f"{x / self.scale:.{digits}g}" for x in (low, high))
            if a != b:
                break
        return f"{a} to {b} {self.unit}"

    def findings(self) -> str:
        """List what was found, with a bar along the frequency axis for each."""
        rows = p.rows(self.result)
        if not rows:
            return '<p class="muted">None. Every check passed at every frequency.</p>'
        items = []
        for row in rows:
            mark = VERDICTS[row.verdict]
            whole = row.spans == ((self.result.frequency[0], self.result.frequency[-1]),)
            ranges = ", ".join(self._range(*span) for span in row.spans[:4])
            if len(row.spans) > 4:
                rest = len(row.spans) - 4
                ranges += f" and {rest} more {'range' if rest == 1 else 'ranges'}"
            least = 2.0  # a lone point stays visible
            bars = "".join(
                f'<rect x="{self._to_x(a / self.scale):.1f}" y="2" height="8" fill="{mark.color}" '
                f'width="{max(least, self._to_x(b / self.scale) - self._to_x(a / self.scale)):.1f}"/>'
                for a, b in row.spans
            )
            strip = (
                f'<svg viewBox="{LEFT} 0 {RIGHT - LEFT} 12" preserveAspectRatio="none" '
                f'style="height:12px" aria-hidden="true">{bars}</svg>'
            )
            name = row.code.replace("_", " ").capitalize()
            items.append(
                f'<li>{_icon(mark.icon, mark.color)}<div style="flex:1;min-width:0">'
                f"<strong>{escape(name)}</strong> "
                f'<span class="muted">({escape(mark.label)}, '
                f"{'whole band' if whole else ranges})</span>"
                f"<p>{escape(row.message)}</p>{'' if whole else strip}</div></li>"
            )
        return f'<ul class="findings">{"".join(items)}</ul>'

    def legend(self, group: Sequence[p.Panel], skip: tuple[str, ...] = ()) -> str:
        """One key for a group of panels, unless each shows a single line."""
        if all(len(q.series) == 1 for q in group):
            return ""
        shown = {s.name: s.role for q in group for s in q.series if s.role not in skip}
        keys = "".join(
            f'<span><svg viewBox="0 0 28 10" aria-hidden="true"><path d="M1 5H27" class="line" '
            f"{_stroke(role)}/></svg>{escape(name)}</span>"
            for name, role in shown.items()
        )
        return f'<div class="legend">{keys}</div>'

    def grid(self, group: Iterable[p.Panel]) -> str:
        """Panels side by side."""
        return f'<div class="grid">{"".join(self.plot(q) for q in group)}</div>'

    def plot(self, panel: p.Panel, ends: Sequence[Candidate] = ()) -> str:
        """One panel as inline SVG. ``ends`` are branches to number at the end of their line."""
        self.panels.append(panel)
        key = len(self.panels) - 1
        low, high = panel.limits

        def to_y(y: Any) -> Any:
            return BOTTOM - (y - low) / (high - low) * (BOTTOM - TOP)

        parts = [
            (
                f'<defs><clipPath id="clip{key}"><rect x="{LEFT}" y="{TOP}" width="{RIGHT - LEFT}" '
                f'height="{BOTTOM - TOP}"/></clipPath><pattern id="hatch{key}" width="7" height="7" '
                'patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                '<path d="M0 0V7" stroke="var(--context)"/></pattern></defs>'
            )
        ]
        for a, b in self.bad:
            x0, x1 = self._to_x(a / self.scale), self._to_x(b / self.scale)
            parts.append(
                f'<rect class="flagged" x="{x0:.1f}" y="{TOP}" width="{max(1.0, x1 - x0):.1f}" '
                f'height="{BOTTOM - TOP}" fill="url(#hatch{key})"/>'
            )
        y_ticks = [-180, -90, 0, 90, 180] if panel.wraps else _ticks(low, high, 5)
        for tick, text in zip(y_ticks, _labels(y_ticks), strict=True):
            y = to_y(tick)
            parts.append(
                f'<path class="gridline" d="M{LEFT} {y:.1f}H{RIGHT}"/>'
                f'<text x="{LEFT - 7}" y="{y + 4:.1f}" text-anchor="end">{text}</text>'
            )
        x_ticks = _ticks(self.x[0], self.x[-1], 8)
        for tick, text in zip(x_ticks, _labels(x_ticks), strict=True):
            parts.append(
                f'<text x="{self._to_x(tick):.1f}" y="{BOTTOM + 17}" '
                f'text-anchor="middle">{text}</text>'
            )
        parts.append(
            f'<path class="axis" d="M{LEFT} {BOTTOM}H{RIGHT}"/>'
            f'<text x="{(LEFT + RIGHT) / 2}" y="{BOTTOM + 35}" text-anchor="middle">'
            f"Frequency ({self.unit})</text>"
        )
        parts.append(f'<g clip-path="url(#clip{key})">')
        order = sorted(panel.series, key=lambda s: s.role != "other")
        for s in order:
            x, y = self._to_x(s.x / self.scale), to_y(s.y)
            if s.std is not None:
                half = p.BAND_STDS * s.std / (high - low) * (BOTTOM - TOP)
                parts += [
                    f'<path class="band" d="{d}" fill="var(--{s.role})"/>'
                    for d in _ribbons(x, y - half, y + half)
                ]
            jumps = np.abs(np.diff(s.y, prepend=s.y[:1])) > 180 if panel.wraps else None
            parts.append(f'<path class="line" d="{_line(x, y, jumps)}" {_stroke(s.role)}/>')
        parts.append("</g>")
        parts += self._off_scale(panel)
        parts += _end_labels(ends, to_y, panel)
        parts.append(f'<line class="cross" y1="{TOP}" y2="{BOTTOM}"/>')
        parts += [f'<circle class="dot" r="4.5" fill="var(--{s.role})"/>' for s in panel.series]
        name = f"{panel.title}. {', '.join(s.name for s in panel.series)}"
        return (
            f"<figure><figcaption>{escape(panel.title)}"
            f"{' (dB)' if panel.label == 'dB' else ''}{' (degrees)' if panel.wraps else ''}"
            f'</figcaption><svg viewBox="0 0 {WIDTH:g} {HEIGHT:g}" data-panel="{key}" tabindex="0" '
            f'role="img" aria-label="{escape(name)}. Arrow keys read values.">'
            f"{''.join(parts)}</svg></figure>"
        )

    def _off_scale(self, panel: p.Panel) -> list[str]:
        """Mark points above or below the panel with a triangle on its edge."""
        low, high = panel.limits
        out = []
        for s in panel.series:
            if s.role == "other":
                continue
            x = self._to_x(s.x / self.scale)
            for beyond, edge, way in ((s.y > high, TOP, -5), (s.y < low, BOTTOM, 5)):
                out += [
                    f'<path d="M{at - 4:.1f} {edge}h8l-4 {way}z" fill="var(--{s.role})"/>'
                    for at in x[beyond]
                ]
        return out

    def data(self) -> str:
        """Numbers for the hover readout, safe to put inside a script element."""
        content = {
            "x": _numbers(self.x),
            "low": float(self.x[0]),
            "high": float(self.x[-1]),
            "unit": self.unit,
            "left": LEFT,
            "top": TOP,
            "bottom": BOTTOM,
            "width": WIDTH,
            "verdicts": [VERDICTS[v].label for v in self.result.verdicts],
            "panels": [
                {
                    "low": q.limits[0],
                    "high": q.limits[1],
                    "right": RIGHT,
                    "label": q.label,
                    "series": [
                        {
                            "name": s.name,
                            "role": s.role,
                            "y": _numbers(s.y),
                            "std": None if s.std is None else _numbers(s.std),
                        }
                        for s in q.series
                    ],
                }
                for q in self.panels
            ],
        }
        text = json.dumps(content, allow_nan=False, separators=(",", ":"))
        return text.replace("<", "\\u003c")

    def table(self) -> str:
        """Every number that was drawn, one row per frequency."""
        r, every = self.result, max(1, int(np.ceil(self.x.size / MAX_ROWS)))
        columns: list[tuple[str, Sequence[str]]] = [
            (f"Frequency ({self.unit})", [f"{x:.6g}" for x in self.x])
        ]
        for c in [r.best] if r.chosen is not None else r.likeliest():
            tail = "" if r.chosen is not None else f", branch {p.signed(c.branch)}"
            columns += [(f"ε{tail}", _complex(c.epsilon)), (f"μ{tail}", _complex(c.mu))]
        columns += [
            (k.upper(), _complex(getattr(r.sparams, k))) for k in ("s11", "s21", "s12", "s22")
        ]
        columns.append(("Verdict", [VERDICTS[v].label for v in r.verdicts]))
        head = "".join(f"<th>{escape(name)}</th>" for name, _ in columns)
        rows = "".join(
            "<tr>" + "".join(f"<td>{cells[i]}</td>" for _, cells in columns) + "</tr>"
            for i in range(0, self.x.size, every)
        )
        kept = "" if every == 1 else f", every {every}th of {self.x.size} points"
        return (
            f"<details><summary>Table of values{kept}</summary>"
            '<p class="muted">Values are ′ − j″ with time dependence exp(+jωt): a negative '
            "imaginary part of ε or μ is loss.</p>"
            f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody>'
            "</table></div></details>"
        )


def _colors() -> str:
    """Colors as CSS variables for light and dark."""
    looks = {name: look.color for name, look in ROLES.items()}
    looks |= {"ink": INK, "muted": MUTED, "grid": GRID, "surface": SURFACE, "context": CONTEXT}

    def block(which: int) -> str:
        return " ".join(f"--{name}: {pair[which]};" for name, pair in looks.items())

    light = f"color-scheme: light; {block(0)}"
    dark = f"color-scheme: dark; {block(1)}"
    return (
        f":root {{ {light} }}\n"
        f"@media (prefers-color-scheme: dark) {{ :root {{ {dark} }} }}\n"
        f':root[data-theme="light"] {{ {light} }}\n:root[data-theme="dark"] {{ {dark} }}'
    )


def _icon(icon: str, color: str) -> str:
    return f'<span class="icon" style="color:{color}" aria-hidden="true">{icon}</span>'


def _facts(result: RetrievalResult) -> str:
    """What went in."""
    f, o = result.frequency, result.options
    scale, unit = p.unit(f)
    items = {
        "Fixture": str(result.sparams.fixture),
        "Band": f"{f[0] / scale:.4g} to {f[-1] / scale:.4g} {unit}, {f.size} points",
        "Thickness": f"{result.thickness * 1e3:.4g} mm",
        "Method": "closed form for ε and μ" if result.method == "general" else "ε only, with μ = 1",
        "Noise of S": f"{o['noise']:.2g}" if o.get("noise") else "not given",
        "Thickness error": f"{o['thickness_std'] * 1e6:.3g} µm"
        if o.get("thickness_std")
        else "not given",
        "Plane error": f"{o['plane_std'] * 1e6:.3g} µm" if o.get("plane_std") else "not given",
        "Cell size": f"{o['period'] * 1e3:.4g} mm" if o.get("period") else "homogeneous sample",
        "Corrections": "; ".join(result.sparams.corrections) or "none",
    }
    cells = "".join(f"<div><dt>{k}</dt><dd>{escape(v)}</dd></div>" for k, v in items.items())
    return f"<dl>{cells}</dl>"


def _candidates(result: RetrievalResult) -> str:
    """Table of the branches with the evidence for each."""

    def middle(x: ComplexArray) -> str:
        good = x[np.isfinite(x)]
        if not good.size:
            return "none"
        return _complex(np.array([np.median(good.real) + 1j * np.median(good.imag)]), 3)[0]

    rows = []
    for c in sorted(result.likeliest(9), key=lambda c: c.branch):
        chosen = result.chosen is not None and c is result.best
        known = np.isfinite(c.turns_off) and np.isfinite(c.turns_error)
        cells = [
            p.signed(c.branch) + (", chosen" if chosen else ""),
            middle(c.epsilon),
            middle(c.mu),
            f"{p.signed_number(c.turns_off, 2)} ± {c.turns_error:.2f}" if known else "unknown",
            f"{c.nonmagnetic_off:.2f}" if np.isfinite(c.nonmagnetic_off) else "unknown",
            "yes" if c.gain else "no",
        ]
        rows.append((chosen, cells))
    names = ["Branch", "Median ε", "Median μ", "Dispersion, turns off", "μ from 1, turns", "Gain"]
    if result.method == "nonmagnetic":  # the permeability was assumed, so it is no evidence
        names = [n for n in names if "μ" not in n]
        rows = [(chosen, [cells[0], cells[1], cells[3], cells[5]]) for chosen, cells in rows]
    head = "".join(f"<th>{name}</th>" for name in names)
    body = "".join(
        f"<tr{' class=chosen' if chosen else ''}>"
        + "".join(f"<td>{cell}</td>" for cell in cells)
        + "</tr>"
        for chosen, cells in rows
    )
    return (
        '<figure><figcaption>Evidence for each branch</figcaption><div class="scroll"><table>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></figure>"
    )


def _stroke(role: str) -> str:
    look: Look = ROLES[role]
    dash = f' stroke-dasharray="{" ".join(f"{x:g}" for x in look.dash)}"' if look.dash else ""
    return f'stroke="var(--{role})" stroke-width="{look.width:g}"{dash}'


def _line(x: FloatArray, y: FloatArray, jumps: Any = None) -> str:
    """Path through the finite points, broken at gaps and jumps."""
    out, pen = [], False
    for i in range(x.size):
        if not np.isfinite(y[i]):
            pen = False
            continue
        broken = jumps is not None and jumps[i]
        # Far off the scale the exact place does not matter, and huge numbers upset renderers.
        out.append(f"{'L' if pen and not broken else 'M'}{x[i]:.1f} {np.clip(y[i], -9e3, 9e3):.1f}")
        pen = True
    return "".join(out)


def _ribbons(x: FloatArray, upper: FloatArray, lower: FloatArray) -> list[str]:
    """Closed outlines around each unbroken stretch between two curves."""
    good = np.isfinite(upper) & np.isfinite(lower)
    step = np.diff(np.concatenate([[0], good.astype(int), [0]]))
    out = []
    for a, b in zip(np.flatnonzero(step == 1), np.flatnonzero(step == -1), strict=True):
        there, back = _line(x[a:b], upper[a:b]), _line(x[a:b][::-1], lower[a:b][::-1])
        out.append(f"{there}L{back[1:]}Z")
    return out


def _end_labels(ends: Sequence[Candidate], to_y: Any, panel: p.Panel) -> list[str]:
    """Number the branches at the right edge, leaving out numbers that would overlap."""
    low, high = panel.limits
    out: list[str] = []
    used: list[float] = []
    for c in sorted(ends, key=lambda c: abs(c.turns_off)):
        value = c.index.real[-1]
        if not (np.isfinite(value) and low <= value <= high):
            continue
        y = float(to_y(value))
        if all(abs(y - other) >= 12 for other in used):
            used.append(y)
            out.append(f'<text x="{RIGHT + 3}" y="{y + 4:.1f}">{p.signed(c.branch)}</text>')
    return out


def _ticks(low: float, high: float, count: int) -> list[float]:
    ticks = MaxNLocator(count, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    slack = 1e-9 * (high - low)
    return [float(t) for t in ticks if low - slack <= t <= high + slack]


def _labels(ticks: Sequence[float]) -> list[str]:
    """Tick labels with the same number of decimals."""
    for digits in range(8):
        if all(abs(round(t, digits) - t) <= 1e-9 * max(1.0, abs(t)) for t in ticks):
            break
    return [p.signed_number(t, digits) for t in ticks]


def _numbers(x: FloatArray) -> list[float | None]:
    return [float(f"{v:.6g}") if np.isfinite(v) else None for v in x]


def _complex(x: ComplexArray, digits: int = 4) -> list[str]:
    return [
        f"{p.signed_number(v.real, digits)} {'−' if v.imag < 0 else '+'} j{abs(v.imag):.{digits}f}"
        if np.isfinite(v)
        else "none"
        for v in x
    ]
