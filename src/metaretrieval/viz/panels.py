"""What each figure shows, worked out once for matplotlib and for the HTML report."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from metaretrieval.branches import real_part
from metaretrieval.conventions import FloatArray
from metaretrieval.result import RetrievalResult, Verdict
from metaretrieval.sparams import SParameters

USABLE = (Verdict.LOCAL_MODEL_SUPPORTED, Verdict.EFFECTIVE_SLAB_ONLY)
BAND_STDS = 2.0  # half-width of the uncertainty bands, in standard deviations
_UNITS = ((1e12, "THz"), (1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz"))


@dataclass(frozen=True, eq=False)
class Series:
    """One line. ``role`` decides how it is drawn."""

    name: str
    x: FloatArray
    y: FloatArray
    role: str
    std: FloatArray | None = None


@dataclass(frozen=True, eq=False)
class Panel:
    """One pair of axes.

    ``wraps`` marks an angle, whose line breaks where it jumps by a turn; ``fine`` asks for thin
    lines, for noise.
    """

    title: str
    label: str
    series: tuple[Series, ...]
    limits: tuple[float, float]
    wraps: bool = False
    fine: bool = False


@dataclass(frozen=True)
class Row:
    """One finding on the verdict strip, with the frequency ranges in hertz it applies to."""

    code: str
    message: str
    verdict: Verdict
    spans: tuple[tuple[float, float], ...] = field(default=())


def unit(frequency: FloatArray) -> tuple[float, str]:
    """Scale and name of the unit that suits the top of the band."""
    for scale, name in _UNITS:
        if frequency[-1] >= scale:
            return scale, name
    return 1.0, "Hz"


def signed(branch: int) -> str:
    """Branch number with a true minus sign."""
    return str(branch).replace("-", "−")


def signed_number(value: float, digits: int) -> str:
    """Fixed-point number with a true minus sign, and none on zero."""
    text = f"{value:.{digits}f}"
    return text.lstrip("-") if float(text) == 0 else text.replace("-", "−")


def spans(where: ArrayLike, frequency: FloatArray) -> tuple[tuple[float, float], ...]:
    """Ranges covered by the marked points. Each reaches halfway to its unmarked neighbours."""
    marked = np.asarray(where, dtype=bool)
    middle = (frequency[1:] + frequency[:-1]) / 2
    edges = np.concatenate([frequency[:1], middle, frequency[-1:]])
    step = np.diff(np.concatenate([[0], marked.astype(int), [0]]))
    starts, stops = np.flatnonzero(step == 1), np.flatnonzero(step == -1)
    return tuple((float(edges[a]), float(edges[b])) for a, b in zip(starts, stops, strict=True))


def flagged(result: RetrievalResult) -> tuple[tuple[float, float], ...]:
    """Frequency ranges whose verdict says not to use the numbers."""
    return spans(~result.verdict_mask(*USABLE), result.frequency)


def rows(result: RetrievalResult) -> list[Row]:
    """Findings from worst to mildest."""
    order = list(Verdict)
    found = sorted(result.findings, key=lambda f: -order.index(f.verdict))
    everywhere = np.ones(result.frequency.size, dtype=bool)
    return [
        Row(
            f.code,
            f.message,
            f.verdict,
            spans(everywhere if f.where is None else f.where, result.frequency),
        )
        for f in found
    ]


def limits(series: Sequence[Series], trusted: FloatArray | None = None) -> tuple[float, float]:
    """Range of the trusted points with their bands, padded.

    A resonance or a badly conditioned point can be hundreds of times larger than the rest of
    the curve; those run off the scale and the figure says so.
    """
    values = []
    for s in series:
        if s.role == "other":
            continue
        keep = np.isfinite(s.y)
        if trusted is not None and trusted.size == s.y.size and np.any(keep & (trusted > 0)):
            keep &= trusted > 0
        spread = 0.0 if s.std is None else BAND_STDS * s.std[keep]
        values += [s.y[keep] - spread, s.y[keep] + spread]
    pooled = np.concatenate(values) if values else np.zeros(1)
    pooled = pooled[np.isfinite(pooled)]
    if pooled.size == 0:
        return -1.0, 1.0
    low, high = (float(x) for x in np.percentile(pooled, [0.5, 99.5]))
    middle = (low + high) / 2
    half = max((high - low) / 2 * 1.12, 0.05 * max(1.0, abs(middle)))
    return middle - half, middle + half


def off_scale(panel: Panel) -> int:
    """Return how many points lie outside the panel."""
    low, high = panel.limits
    return sum(
        int(np.sum(np.isfinite(s.y) & ((s.y < low) | (s.y > high))))
        for s in panel.series
        if s.role != "other"
    )


def material(
    result: RetrievalResult, expected: dict[str, ArrayLike] | None = None
) -> list[list[Panel]]:
    """Real part and loss of eps, and of mu unless it was assumed to be 1.

    ``expected`` holds known values under ``"epsilon"`` and ``"mu"`` to draw for comparison.
    Without a chosen branch the three likeliest candidates are drawn instead of one answer.
    """
    f = result.frequency
    trusted = result.verdict_mask(*USABLE).astype(np.float64)
    names = ["epsilon"] if result.method == "nonmagnetic" else ["epsilon", "mu"]
    out: list[list[Panel]] = [[], []]
    for name in names:
        symbol = "ε" if name == "epsilon" else "μ"
        word = "Permittivity" if name == "epsilon" else "Permeability"
        parts: tuple[list[Series], list[Series]] = ([], [])
        if result.chosen is None:
            for rank, c in enumerate(result.likeliest()):
                value = getattr(c, name)
                for part, y in zip(parts, (value.real, -value.imag), strict=True):
                    part.append(Series(f"branch {signed(c.branch)}", f, y, f"option{rank}"))
        else:
            value = getattr(result, name)
            std = getattr(result, f"{name}_std") if result.has_uncertainty else None
            parts[0].append(Series(symbol, f, value.real, name, None if std is None else std.real))
            parts[1].append(Series(symbol, f, -value.imag, name, None if std is None else std.imag))
        if expected is not None and name in expected:
            known = np.broadcast_to(np.asarray(expected[name], dtype=np.complex128), f.shape)
            parts[0].append(Series("expected", f, known.real.copy(), "expected"))
            parts[1].append(Series("expected", f, -known.imag, "expected"))
        for row, part, mark, tail in zip(out, parts, "′″", ("", ", loss"), strict=True):
            title = f"{word} {symbol}{mark}{tail}"
            row.append(Panel(title, f"{symbol}{mark}", tuple(part), limits(part, trusted)))
    return out


def scattering(
    data: SParameters, model: SParameters | None, model_name: str = "refit"
) -> list[list[Panel]]:
    """Magnitude and phase of reflection and transmission, colored by the driven port."""
    f = data.frequency
    out: list[list[Panel]] = [[], []]
    for word, pair in (("Reflection", ("s11", "s22")), ("Transmission", ("s21", "s12"))):
        size: list[Series] = []
        phase: list[Series] = []
        entries = [(data, name, name.upper(), f"port{k + 1}") for k, name in enumerate(pair)]
        if model is not None:
            entries.append((model, pair[0], model_name, "model"))
            if not np.allclose(getattr(model, pair[0]), getattr(model, pair[1]), equal_nan=True):
                entries.append((model, pair[1], model_name, "model"))
        for source, name, label, role in entries:
            s = getattr(source, name)
            with np.errstate(divide="ignore"):
                size.append(Series(label, f, 20 * np.log10(np.abs(s)), role))
            phase.append(Series(label, f, np.degrees(np.angle(s)), role))
        out[0].append(Panel(f"{word}, magnitude", "dB", tuple(size), limits(size)))
        out[1].append(Panel(f"{word}, phase", "degrees", tuple(phase), (-190, 190), wraps=True))
    return out


def residual(data: SParameters, model: SParameters) -> list[Panel]:
    """Magnitude of data minus model for all four entries."""
    f = data.frequency
    out = []
    for word, pair in (("Reflection", ("s11", "s22")), ("Transmission", ("s21", "s12"))):
        series = [
            Series(n.upper(), f, np.abs(getattr(data, n) - getattr(model, n)), f"port{k + 1}")
            for k, n in enumerate(pair)
        ]
        top = max(float(np.nanmax(s.y)) for s in series)
        title = f"{word}, misfit"
        out.append(Panel(title, "|data − model|", tuple(series), (0, 1.1 * top), fine=True))
    return out


def branch_map(result: RetrievalResult) -> Panel:
    """Real index of every branch, and the shape the Kramers-Kronig relation gives.

    That relation fixes the index up to a constant from the part of the absorption outside the
    band, so its curve is shifted to the mean of the likeliest branch.
    """
    f = result.frequency
    best = result.best if result.chosen is not None else result.likeliest(1)[0]
    series = [
        Series(f"branch {signed(c.branch)}", f, c.index.real, "other")
        for c in result.candidates
        if c is not best or result.chosen is None
    ]
    if result.chosen is not None:
        series.append(Series(f"branch {signed(best.branch)}, chosen", f, best.index.real, "chosen"))
    shape = real_part(f, np.nan_to_num(-best.index.imag))
    good = np.isfinite(best.index.real) & result.verdict_mask(*USABLE, Verdict.AMBIGUOUS_BRANCH)
    if not np.any(good):
        good = np.isfinite(best.index.real)
    shift = float(np.median((best.index.real - shape)[good])) if np.any(good) else 0.0
    series.append(Series("shape expected from the loss", f, shape + shift, "expected"))
    near = [c.index.real[good] for c in result.likeliest()] if np.any(good) else [np.zeros(1)]
    low, high = (float(g(np.concatenate(near))) for g in (np.min, np.max))
    pad = 0.08 * max(high - low, 0.1)
    return Panel("Index n′ of every branch", "n′", tuple(series), (low - pad, high + pad))
