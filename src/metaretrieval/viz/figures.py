"""Matplotlib figures of a retrieval, a joint fit and a dispersion fit."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike

from metaretrieval.branches import MAX_OFFSET
from metaretrieval.conventions import FloatArray
from metaretrieval.fitting import FitResult
from metaretrieval.materials import DispersionFit
from metaretrieval.result import RetrievalResult, Verdict
from metaretrieval.viz import panels as p
from metaretrieval.viz.style import CONTEXT, MUTED, ROLES, SIZES, VERDICTS, Size, rc

Span = tuple[float, float]


def plot_material(
    result: RetrievalResult,
    *,
    expected: dict[str, ArrayLike] | None = None,
    size: Size = "screen",
    title: str = "",
) -> Figure:
    """Permittivity and permeability, with uncertainty bands and unusable ranges hatched."""
    grid = p.material(result, expected)
    with plt.rc_context(rc(size)):
        figure = _grid(grid, result.frequency, p.flagged(result), size)
        _heading(figure, title or f"Retrieved material, {_describe(result)}")
        _note(figure, _material_note(result, grid))
    return figure


def plot_sparams(result: RetrievalResult, *, size: Size = "screen", title: str = "") -> Figure:
    """Measured S-parameters with those of the retrieved slab on top."""
    model = result.refit() if result.chosen is not None else None
    grid = p.scattering(result.sparams, model)
    with plt.rc_context(rc(size)):
        figure = _grid(grid, result.frequency, p.flagged(result), size)
        _heading(figure, title or f"S-parameters, {_describe(result)}")
        _note(figure, _hatch_note(result))
    return figure


def plot_branches(result: RetrievalResult, *, size: Size = "screen", title: str = "") -> Figure:
    """Every phase branch, and how far each is from a whole number of turns."""
    panel = p.branch_map(result)
    width, height, _ = SIZES[size]
    with plt.rc_context(rc(size)):
        figure = plt.figure(figsize=(width, 1.7 * height), layout="constrained")
        left, right = figure.subplots(1, 2, width_ratios=[2.2, 1])
        _draw(left, panel, *p.unit(result.frequency), p.flagged(result))
        _end_labels(left, panel, result, p.unit(result.frequency)[0])
        _legend(left, panel, skip=("other",))
        _turns(right, result)
        _heading(figure, title or f"Phase branches, {_describe(result)}")
        _note(figure, result.branch_reason)
    return figure


def plot_verdict(result: RetrievalResult, *, size: Size = "screen", title: str = "") -> Figure:
    """Which findings apply where."""
    rows = p.rows(result)
    width, _, font = SIZES[size]
    with plt.rc_context(rc(size)):
        height = (4.5 + 2.6 * max(1, len(rows))) * font / 72 + 0.5
        figure = plt.figure(figsize=(width, height), layout="constrained")
        _strip(figure.subplots(), result, rows)
        mark = VERDICTS[result.verdict]
        _heading(figure, title or f"{mark.icon} {mark.label.capitalize()}, {_describe(result)}")
        _note(figure, result.verdict.meaning)
    return figure


def plot_summary(result: RetrievalResult, *, size: Size = "screen", title: str = "") -> Figure:
    """Material, branches and findings on one page."""
    grid = p.material(result)
    rows = p.rows(result)
    scale, name = p.unit(result.frequency)
    width, height, font = SIZES[size]
    strip = (3.5 + 2.4 * max(1, len(rows))) * font / 72 / height
    with plt.rc_context(rc(size)):
        shared = len(grid[0][0].series) > 1
        head = 2 * font / 72 / height
        total = height * (2 + 1.3 + strip + head * shared) + 0.6
        figure = plt.figure(figsize=(width, total), layout="constrained")
        ratios = [head] * shared + [1, 1, 1.3, strip]
        spec = figure.add_gridspec(len(ratios), 6, height_ratios=ratios)
        if shared:
            _legend_row(figure.add_subplot(spec[0, :]), grid[0][0])
        columns = len(grid[0])
        for i, line in enumerate(grid):
            for j, panel in enumerate(line):
                axes = figure.add_subplot(
                    spec[i + shared, j * 6 // columns : (j + 1) * 6 // columns]
                )
                _draw(axes, panel, scale, name, p.flagged(result), labelled=i == 1)
        panel = p.branch_map(result)
        axes = figure.add_subplot(spec[-2, :4])
        _draw(axes, panel, scale, name, p.flagged(result))
        _end_labels(axes, panel, result, scale)
        _legend(axes, panel, skip=("other",))
        _turns(figure.add_subplot(spec[-2, 4:]), result)
        _strip(figure.add_subplot(spec[-1, :]), result, rows)
        mark = VERDICTS[result.verdict]
        _heading(figure, title or f"{mark.icon} {mark.label.capitalize()}, {_describe(result)}")
        _note(figure, _material_note(result, grid))
    return figure


def plot_fit(fitted: FitResult, *, size: Size = "screen", title: str = "") -> Figure:
    """S-parameters as recorded, the fitted slab on top, and the misfit below."""
    data, model = fitted.sparams, fitted.model()
    grid = [*p.scattering(data, model, "fit"), p.residual(data, model)]
    with plt.rc_context(rc(size)):
        figure = _grid(grid, data.frequency, (), size)
        sign = "reversed" if fitted.reflection_sign < 0 else "as recorded"
        _heading(figure, title or f"Joint fit, {data.fixture}, {data.source or 'no source given'}")
        mark = VERDICTS[fitted.verdict]
        _note(
            figure,
            f"{mark.icon} {mark.label.capitalize()}. Rms misfit {fitted.rms:.2g} with the "
            f"reflection sign {sign}, {fitted.rms_other_sign:.2g} with the other sign.",
        )
    return figure


def plot_dispersion(
    fitted: DispersionFit,
    *,
    symbol: str = "ε",
    std: ArrayLike | None = None,
    size: Size = "screen",
    title: str = "",
) -> Figure:
    """Points, fitted model and residual, for the real part and the loss."""
    f, v, model = fitted.frequency, fitted.values, fitted.model(fitted.frequency)
    spread = None if std is None else np.broadcast_to(np.asarray(std, np.complex128), f.shape)
    role = "mu" if symbol.startswith("μ") else "epsilon"
    grid: list[list[p.Panel]] = [[], []]
    for mark, tail, data, curve, error in (
        ("′", "", v.real, model.real, None if spread is None else spread.real),
        ("″", ", loss", -v.imag, -model.imag, None if spread is None else spread.imag),
    ):
        top = (p.Series("data", f, data, role, error), p.Series("model", f, curve, "model"))
        left_over = (p.Series("data − model", f, data - curve, role, error),)
        high = max(abs(x) for x in p.limits(left_over))
        grid[0].append(p.Panel(f"{symbol}{mark}{tail}", f"{symbol}{mark}", top, p.limits(top)))
        grid[1].append(
            p.Panel("Data − model", f"Δ{symbol}{mark}", left_over, (-high, high), fine=True)
        )
    with plt.rc_context(rc(size)):
        figure = _grid(grid, f, (), size)
        _heading(figure, title or f"Dispersion model of {symbol}")
        _note(figure, f"Rms residual {fitted.rms:.2g}.")
    return figure


def compare(
    results: Mapping[str, RetrievalResult],
    *,
    expected: dict[str, ArrayLike] | None = None,
    size: Size = "screen",
    title: str = "",
) -> Figure:
    """Materials retrieved from up to eight sources on shared axes.

    ``expected`` holds one known value, or a frequency-independent one, per quantity.
    Points with an unusable verdict are left thin.
    """
    if not 1 <= len(results) <= 8:
        raise ValueError(f"compare draws 1 to 8 results, got {len(results)}")
    everything = np.unique(np.concatenate([r.frequency for r in results.values()]))
    show_mu = any(r.method != "nonmagnetic" for r in results.values())
    grid: list[list[p.Panel]] = [[], []]
    for name in ("epsilon", "mu") if show_mu else ("epsilon",):
        symbol = "ε" if name == "epsilon" else "μ"
        word = "Permittivity" if name == "epsilon" else "Permeability"
        real: list[p.Series] = []
        loss: list[p.Series] = []
        for i, (label, r) in enumerate(results.items()):
            if name == "mu" and r.method == "nonmagnetic":
                continue
            good = r.verdict_mask(*p.USABLE)
            value = np.where(good, getattr(r, name), complex(np.nan, np.nan))
            real.append(p.Series(label, r.frequency, value.real, f"source{i}"))
            loss.append(p.Series(label, r.frequency, -value.imag, f"source{i}"))
        if expected is not None and name in expected:
            known = np.broadcast_to(np.asarray(expected[name], np.complex128), everything.shape)
            real.append(p.Series("expected", everything, known.real.copy(), "expected"))
            loss.append(p.Series("expected", everything, -known.imag, "expected"))
        for line, part, mark, tail in ((grid[0], real, "′", ""), (grid[1], loss, "″", ", loss")):
            line.append(
                p.Panel(f"{word} {symbol}{mark}{tail}", f"{symbol}{mark}", tuple(part), _hull(part))
            )
    left_out = [
        f"{label}: {np.sum(~r.verdict_mask(*p.USABLE))} of {r.frequency.size}"
        for label, r in results.items()
        if not np.all(r.verdict_mask(*p.USABLE))
    ]
    with plt.rc_context(rc(size)):
        figure = _grid(grid, everything, (), size)
        _heading(figure, title or "Retrieved material by source")
        if left_out:
            _note(figure, "Points left out for their verdict: " + "; ".join(left_out) + ".")
    return figure


# --- drawing -----------------------------------------------------------------


def _hull(series: Sequence[p.Series]) -> Span:
    return p.limits([s for s in series if np.any(np.isfinite(s.y))])


def _describe(result: RetrievalResult) -> str:
    text = f"{result.thickness * 1e3:.4g} mm in {result.sparams.fixture}"
    return f"{text}, {result.sparams.source}" if result.sparams.source else text


def _grid(
    grid: Sequence[Sequence[p.Panel]], frequency: FloatArray, bad: Sequence[Span], size: Size
) -> Figure:
    """One pair of axes per panel, with the frequency labelled on the bottom row.

    The lower rows show the same series as the first, so only the first row has a legend. If all
    its panels share their series, one legend above them serves the whole figure.
    """
    scale, name = p.unit(frequency)
    width, height, font = SIZES[size]
    names = [{s.name for s in panel.series} for panel in grid[0]]
    shared = len(names[0]) > 1 and all(n == names[0] for n in names)
    head = 2 * font / 72 / height
    total = height * (len(grid) + head * shared) + 0.6
    figure = plt.figure(figsize=(width, total), layout="constrained")
    ratios = [head] * shared + [1.0] * len(grid)
    spec = figure.add_gridspec(len(ratios), len(grid[0]), height_ratios=ratios)
    if shared:
        _legend_row(figure.add_subplot(spec[0, :]), grid[0][0])
    for i, line in enumerate(grid):
        for j, panel in enumerate(line):
            axes = figure.add_subplot(spec[i + shared, j])
            last = i == len(grid) - 1
            _draw(axes, panel, scale, name, bad, labelled=last)
            axes.tick_params(labelbottom=last)
            if i == 0 and not shared:
                _legend(axes, panel)
    return figure


def _draw(
    axes: Axes, panel: p.Panel, scale: float, unit: str, bad: Sequence[Span], labelled: bool = True
) -> None:
    low, high = panel.limits
    for a, b in bad:
        axes.axvspan(
            a / scale,
            b / scale,
            facecolor="none",
            edgecolor=CONTEXT[0],
            hatch="////",
            lw=0,
            zorder=0,
        )
    for s in panel.series:
        look = ROLES[s.role]
        x = s.x / scale
        if s.std is not None:
            spread = p.BAND_STDS * s.std
            axes.fill_between(x, s.y - spread, s.y + spread, color=look.color[0], alpha=0.18, lw=0)
        axes.plot(
            x,
            unwrapped_gaps(s.y) if panel.wraps else s.y,
            color=look.color[0],
            lw=(0.6 if panel.fine else 1.0) * look.width * plt.rcParams["font.size"] / 10,
            ls=(0, look.dash) if look.dash else "-",
            solid_capstyle="round",
            label=s.name,
            zorder=2 if s.role == "other" else 3,
        )
        if s.role != "other":
            for edge, marker, out in ((high, "^", s.y > high), (low, "v", s.y < low)):
                if np.any(out):
                    axes.plot(
                        x[out],
                        np.full(int(np.sum(out)), edge),
                        marker,
                        color=look.color[0],
                        ms=4,
                        clip_on=False,
                        label="_off scale",
                    )
    axes.set_xlim(*(x / scale for x in _reach(panel)))
    axes.set_ylim(low, high)
    axes.set_title(panel.title)
    axes.set_ylabel(panel.label)
    axes.yaxis.set_major_locator(MaxNLocator(5))
    if panel.wraps:
        axes.set_yticks([-180, -90, 0, 90, 180])
    if labelled:
        axes.set_xlabel(f"Frequency ({unit})")


def _reach(panel: p.Panel) -> Span:
    """Lowest and highest frequency of any line."""
    return min(s.x[0] for s in panel.series), max(s.x[-1] for s in panel.series)


def unwrapped_gaps(y: FloatArray) -> FloatArray:
    """Blank the point after each jump of more than half a turn, so no line crosses the panel."""
    out = y.copy()
    out[1:][np.abs(np.diff(y)) > 180] = np.nan
    return out


def _handles(series: Sequence[p.Series]) -> list[Line2D]:
    out = []
    for s in {s.name: s for s in series}.values():
        look = ROLES[s.role]
        style: Any = (0, look.dash) if look.dash else "-"
        out.append(Line2D([], [], color=look.color[0], lw=look.width, ls=style, label=s.name))
    return out


def _legend(axes: Axes, panel: p.Panel, skip: tuple[str, ...] = ()) -> None:
    shown = [s for s in panel.series if s.role not in skip]
    if len(panel.series) > 1:
        axes.legend(handles=_handles(shown), loc="best", handlelength=2.4)


def _legend_row(axes: Axes, panel: p.Panel) -> None:
    """Use a whole row of the layout for one legend, clear of every line."""
    axes.set_axis_off()
    axes.legend(handles=_handles(panel.series), loc="center left", ncols=4, borderaxespad=0)


def _end_labels(axes: Axes, panel: p.Panel, result: RetrievalResult, scale: float) -> None:
    """Write each branch number at the right end of its line, if that end is on the scale."""
    low, high = panel.limits
    last = result.frequency[-1] / scale
    for c in result.candidates:
        y = c.index.real[-1]
        if np.isfinite(y) and low <= y <= high:
            axes.annotate(
                p.signed(c.branch),
                (last, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=MUTED[0],
                annotation_clip=False,
            )


def _turns(axes: Axes, result: RetrievalResult) -> None:
    """Distance of each branch from a whole number of turns, with its standard error."""
    axes.axvspan(-MAX_OFFSET, MAX_OFFSET, color=ROLES["chosen"].color[0], alpha=0.10, lw=0)
    for c in result.likeliest(7):
        chosen = result.chosen is not None and c is result.best
        color = ROLES["chosen"].color[0] if chosen else MUTED[0]
        if np.isfinite(c.turns_off):
            error = c.turns_error if np.isfinite(c.turns_error) else 0.0
            axes.errorbar(c.turns_off, c.branch, xerr=error, fmt="o", color=color, ms=6, lw=1.5)
    axes.yaxis.set_major_locator(MaxNLocator(8, integer=True))
    axes.margins(x=0.12, y=0.12)
    axes.set_ylabel("Branch")
    axes.set_xlabel("Turns off")
    axes.set_title("Turns off, by branch")
    axes.xaxis.set_major_locator(MaxNLocator(5, integer=True))


def _strip(axes: Axes, result: RetrievalResult, rows: Sequence[p.Row]) -> None:
    """One bar per finding, along the frequency axis."""
    scale, name = p.unit(result.frequency)
    shown = list(rows) or [
        p.Row(
            "NO_FINDINGS",
            "",
            Verdict.LOCAL_MODEL_SUPPORTED,
            ((result.frequency[0], result.frequency[-1]),),
        )
    ]
    least = (result.frequency[-1] - result.frequency[0]) / 200  # a lone point stays visible
    across = axes.get_yaxis_transform()
    for i, row in enumerate(shown):
        mark = VERDICTS[row.verdict]
        bars = [(a / scale, max(b - a, least) / scale) for a, b in row.spans]
        axes.broken_barh(bars, (i + 0.05, 0.3), color=mark.color, lw=0)
        axes.text(0, i - 0.05, mark.icon, transform=across, color=mark.color, va="bottom")
        text = f"{row.code.replace('_', ' ').capitalize()} ({mark.label})"
        axes.annotate(
            text, (0, i - 0.05), xycoords=across, xytext=(1.5, 0), textcoords="offset fontsize"
        )
    axes.set_yticks([])
    axes.spines["left"].set_visible(False)
    axes.set_ylim(len(shown) - 0.5, -0.6)
    axes.set_xlim(result.frequency[0] / scale, result.frequency[-1] / scale)
    axes.grid(visible=False, axis="y")
    axes.set_xlabel(f"Frequency ({name})")
    axes.set_title("Findings")


def _heading(figure: Figure, text: str) -> None:
    figure.suptitle(text, x=0.01, ha="left", fontweight="bold")


def _note(figure: Figure, text: str) -> None:
    """Put a line of small print under the figure."""
    if text:
        figure.supxlabel(
            text,
            x=0.01,
            ha="left",
            color=MUTED[0],
            fontsize=0.9 * plt.rcParams["font.size"],
            wrap=True,
        )


def _hatch_note(result: RetrievalResult) -> str:
    bad = sorted({v for v in result.verdicts if v not in p.USABLE}, key=list(Verdict).index)
    if not bad:
        return ""
    names = ", ".join(VERDICTS[v].label for v in bad)
    return f"Hatched: {names}."


def _material_note(result: RetrievalResult, grid: Sequence[Sequence[p.Panel]]) -> str:
    parts = [_hatch_note(result)]
    if result.chosen is None:
        parts.append("The branch is ambiguous: the likeliest candidates are drawn.")
    elif result.has_uncertainty:
        parts.append(f"Bands: ±{p.BAND_STDS:g} standard deviations.")
    if any(p.off_scale(panel) for line in grid for panel in line):
        parts.append("Triangles: off the scale.")
    if result.method == "nonmagnetic":
        parts.append("μ = 1 was assumed.")
    return " ".join(x for x in parts if x)
