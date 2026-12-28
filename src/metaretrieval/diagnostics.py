"""Checks that decide how far a retrieval can be trusted."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from metaretrieval.branches import floor_above_vacuum
from metaretrieval.conventions import C0, ComplexArray
from metaretrieval.result import Candidate, Finding, RetrievalResult, Verdict, mask
from metaretrieval.uncertainty import NOMINAL_NOISE, Errors

if TYPE_CHECKING:
    from metaretrieval.sparams import SParameters

MIN_TRANSMISSION = 1e-4  # -80 dB, below which the phase through the slab is noise
MAX_GROWTH = 50.0  # error of eps or mu, relative to its size, per unit error of S
MAX_ELECTRIC_CELL = 0.25  # cell size over the wavelength inside
AGREEMENT = 0.05  # relative difference allowed between two thicknesses
MAX_BELOW = 0.1  # how far below one a value may lie without rising with frequency
MISFIT = 0.05  # rms of S that a nonmagnetic slab may leave unexplained


def _interpolate(f: np.ndarray, f_other: np.ndarray, values: ComplexArray) -> ComplexArray:
    good = np.isfinite(values)
    re = np.interp(f, f_other[good], values.real[good], left=np.nan, right=np.nan)
    im = np.interp(f, f_other[good], values.imag[good], left=np.nan, right=np.nan)
    return np.asarray(re + 1j * im)


def _gap(f: np.ndarray, a: Candidate, f_other: np.ndarray, b: Candidate) -> np.ndarray:
    """Relative difference between two candidates at each frequency."""
    parts = []
    for x, y in ((a.epsilon, b.epsilon), (a.mu, b.mu)):
        y_here = _interpolate(f, f_other, y)
        parts.append(np.abs(x - y_here) / np.maximum(np.abs(x), 1.0))
    return np.asarray(np.maximum(*parts))


def match(
    frequency: np.ndarray, candidates: Sequence[Candidate], second: RetrievalResult
) -> list[int]:
    """Positions of the candidates that agree with some branch of a second thickness."""
    f, g = frequency, second.frequency
    if not np.any((f >= g[0]) & (f <= g[-1])):
        raise ValueError(
            f"the second thickness covers {g[0] / 1e9:.4g} to {g[-1] / 1e9:.4g} GHz and shares no "
            f"frequency with the first, {f[0] / 1e9:.4g} to {f[-1] / 1e9:.4g} GHz"
        )
    size = [min(_median(_gap(f, c, g, other)) for other in second.candidates) for c in candidates]
    close = min(AGREEMENT, 3 * max(min(size), 1e-3))
    return [i for i, gap in enumerate(size) if gap < close]


def _median(x: np.ndarray) -> float:
    return float(np.nanmedian(x)) if np.isfinite(x).any() else float("inf")


def examine(
    result: RetrievalResult,
    period: float | None,
    second: RetrievalResult | None,
    errors: Errors,
) -> list[Finding]:
    """Run every check and return what was found."""
    findings = _measurement(result.sparams, errors.noise)
    if result.chosen is None:
        findings.append(Finding("BRANCH", result.branch_reason, Verdict.AMBIGUOUS_BRANCH))
    findings += _phase_step(result)
    if result.chosen is not None:
        findings += _conditioning(result, errors)
        findings += _material(result, errors)
        findings += _causality(result, period)
        findings += _locality(result, period, second)
    return findings


def _measurement(s: SParameters, noise: float) -> list[Finding]:
    """Properties of the raw S-parameters."""
    slack = max(0.02, 5 * noise)
    out = []

    def add(code: str, bad: np.ndarray, message: str, verdict: Verdict) -> None:
        if np.any(bad):
            out.append(Finding(code, message, verdict, mask(bad)))

    finite = np.all(np.isfinite(s.s), axis=(1, 2))
    add("NOT_FINITE", ~finite, "S contains NaN or infinity.", Verdict.INSUFFICIENT_DATA)
    weak = np.abs(s.s21) < max(MIN_TRANSMISSION, 3 * noise)
    add(
        "NO_TRANSMISSION",
        weak,
        "Almost nothing passes the slab, so its phase is unknown. Use a thinner sample.",
        Verdict.INSUFFICIENT_DATA,
    )
    excess = float(np.nanmax(s.power, initial=0))
    add(
        "NOT_PASSIVE",
        s.power > 1 + slack,
        f"Reflected plus transmitted power reaches {excess:.3f}. Check the calibration.",
        Verdict.INCONSISTENT_DATA,
    )
    one_way = np.abs(s.s21 - s.s12)
    add(
        "NOT_RECIPROCAL",
        one_way > 1.5 * slack,
        f"S21 and S12 differ by up to {np.nanmax(one_way):.3f}.",
        Verdict.INCONSISTENT_DATA,
    )
    uneven = np.abs(s.s11 - s.s22)
    add(
        "NOT_SYMMETRIC",
        uneven > 5 * slack,
        f"S11 and S22 differ by up to {np.nanmax(uneven):.3f}. Either a reference plane is off "
        "or the sample has different faces; this model covers neither.",
        Verdict.INCONSISTENT_DATA,
    )
    return out


def _phase_step(result: RetrievalResult) -> list[Finding]:
    """Look for steps between neighbouring frequencies too large to follow."""
    c = result.candidates[0] if result.chosen is None else result.best
    phase = c.gamma.imag * result.thickness
    step = np.abs(np.diff(phase))
    if step.size and np.nanmax(step, initial=0) > 0.75 * np.pi:
        at = result.frequency[int(np.nanargmax(step))]
        return [
            Finding(
                "PHASE_STEP",
                f"The phase through the slab jumps near {at / 1e9:.4g} GHz, so the branch may "
                "change there. Use a finer frequency step.",
                Verdict.AMBIGUOUS_BRANCH,
            )
        ]
    return []


def _conditioning(result: RetrievalResult, errors: Errors) -> list[Finding]:
    """Find frequencies where the inversion multiplies errors, as at half-wave thickness."""
    from metaretrieval.retrieval import invert
    from metaretrieval.uncertainty import propagate, propagate_nonmagnetic

    s, d = result.sparams, result.thickness
    unit = Errors(noise=max(errors.noise, NOMINAL_NOISE))
    if result.method == "general":
        _, decay = invert((s.s11 + s.s22) / 2, (s.s21 + s.s12) / 2)
        with np.errstate(invalid="ignore"):
            turns = np.round((result.best.gamma * d - decay).imag / (2 * np.pi))
        eps_std, mu_std = propagate(s, d, turns, unit, invert)(0)
    else:
        eps_std = propagate_nonmagnetic(s, d, result.epsilon, unit)
        mu_std = np.zeros_like(eps_std)
    growth = np.maximum(
        np.abs(eps_std) / np.maximum(np.abs(result.epsilon), 1),
        np.abs(mu_std) / np.maximum(np.abs(result.mu), 1),
    )
    bad = ~(growth < MAX_GROWTH * NOMINAL_NOISE)
    if not bad.any():
        return []
    half_wave = np.abs((s.s11 + s.s22) / 2) < 0.2
    code = "HALF_WAVE" if np.any(bad & half_wave) else "SENSITIVE"
    hint = (
        "The slab reflects almost nothing here, so its impedance is lost. If the sample is not "
        "magnetic, use retrieve_nonmagnetic()."
        if code == "HALF_WAVE" and result.method == "general"
        else "Small errors in S give large errors in the material here."
    )
    return [Finding(code, hint, Verdict.ILL_CONDITIONED, mask(bad))]


def _material(result: RetrievalResult, errors: Errors) -> list[Finding]:
    """Check that the material could exist."""
    out = []
    slack = max(0.02, 3 * errors.noise)
    eps_slack = slack * np.maximum(1, np.abs(result.epsilon)) + 3 * result.epsilon_std.imag
    mu_slack = slack * np.maximum(1, np.abs(result.mu)) + 3 * result.mu_std.imag
    gain = (result.epsilon.imag > eps_slack) | (result.mu.imag > mu_slack)
    if gain.any():
        out.append(
            Finding(
                "GAIN",
                "The permittivity or permeability shows gain, which a passive material cannot. "
                "Look for a wrong thickness or reference plane, or a cell that does not act as "
                "a material.",
                Verdict.EFFECTIVE_SLAB_ONLY,
                mask(gain),
            )
        )
    if result.method == "nonmagnetic" and result.best.misfit > max(MISFIT, 5 * errors.noise):
        out.append(
            Finding(
                "NOT_NONMAGNETIC",
                f"No nonmagnetic slab gives these S-parameters (rms difference "
                f"{result.best.misfit:.3f}). Check the sign of S11, the reference planes and the "
                "thickness, or use retrieve().",
                Verdict.INCONSISTENT_DATA,
            )
        )
    return out


def _causality(result: RetrievalResult, period: float | None) -> list[Finding]:
    """Look for values below one that do not rise with frequency as they must."""
    f = result.frequency
    values = [("permittivity", result.epsilon, result.epsilon_std.real)]
    if result.method == "general" and period is None:
        # Currents in metal inclusions may hold the permeability of a structure below one.
        values.append(("permeability", result.mu, result.mu_std.real))
    low = {}
    for name, value, std in values:
        floor, error = floor_above_vacuum(f, value, std)
        if floor < -max(MAX_BELOW, 3 * error):
            low[name] = floor
    if not low:
        return []
    message = (
        f"The {' and the '.join(low)} would be below one without rising with frequency, which no "
        "passive material allows. "
    )
    if all(np.nanmedian(x.real) < 0 for x in (result.epsilon, result.mu)):
        message += (
            "Both are negative, which is what data recorded with exp(-iwt) give. If these are, "
            "use conjugate()."
        )
        return [Finding("NOT_CAUSAL", message, Verdict.EFFECTIVE_SLAB_ONLY)]
    message += "Check the thickness first: S fixes only its product with each of the two values."
    most = result.thickness * (1 + min(low.values()))
    if most > 0 and not np.any(result.sparams.fixture.transverse_wavenumber(f)):
        message += f" With these data it is at most about {1e3 * most:.3g} mm."
    if "permeability" in low:
        message += " If the sample contains metal, pass its cell size as period."
    return [Finding("NOT_CAUSAL", message, Verdict.EFFECTIVE_SLAB_ONLY)]


def _locality(
    result: RetrievalResult, period: float | None, second: RetrievalResult | None
) -> list[Finding]:
    """Check cell size and agreement between thicknesses."""
    out = []
    if second is not None:
        f = result.frequency
        gaps = [_gap(f, result.best, second.frequency, c) for c in second.candidates]
        gap = min(gaps, key=_median)
        bad = gap > AGREEMENT
        if bad.any():
            out.append(
                Finding(
                    "THICKNESS_DEPENDENT",
                    f"The two thicknesses give values up to {np.nanmax(gap):.0%} apart.",
                    Verdict.EFFECTIVE_SLAB_ONLY,
                    mask(bad),
                )
            )
    if period is None:
        return out
    if second is None:
        out.append(
            Finding(
                "ONE_THICKNESS",
                "A structured sample needs a second thickness to show that its values belong to "
                "a material and not to this slab.",
                Verdict.EFFECTIVE_SLAB_ONLY,
            )
        )
    inside = period * result.frequency / C0 * np.maximum(np.abs(result.index), 1)
    for low, high, verdict in (
        (MAX_ELECTRIC_CELL, 0.5, Verdict.EFFECTIVE_SLAB_ONLY),
        (0.5, np.inf, Verdict.MULTIMODE_OR_NONLOCAL),
    ):
        bad = (inside > low) & (inside <= high)
        if bad.any():
            out.append(
                Finding(
                    "LARGE_CELL",
                    f"The cell is {np.nanmax(inside[bad]):.2f} wavelengths wide inside the "
                    f"sample; a material description needs less than {low:g}.",
                    verdict,
                    mask(bad),
                )
            )
    return out
