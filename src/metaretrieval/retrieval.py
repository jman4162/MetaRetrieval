"""Effective permittivity and permeability of a slab from its two-port S-parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from metaretrieval import diagnostics
from metaretrieval.branches import pick, turns_off
from metaretrieval.conventions import C0, ComplexArray, FloatArray, wavenumber
from metaretrieval.fixtures import Fixture
from metaretrieval.forward import slab_scattering
from metaretrieval.result import Candidate, Finding, RetrievalResult, Verdict
from metaretrieval.sparams import SParameters
from metaretrieval.uncertainty import Errors, propagate, propagate_nonmagnetic

MAX_INDEX = 10.0  # candidates beyond this index at mid-band are not listed


@dataclass(frozen=True, eq=False)
class _Slab:
    """The parts of the inversion that do not depend on the branch."""

    impedance: ComplexArray
    decay: ComplexArray  # gamma * thickness, with the phase continuous along the band
    turns: FloatArray  # whole turns added to the principal value to make it continuous


def mean_response(s: SParameters) -> tuple[ComplexArray, ComplexArray]:
    """Reflection and transmission averaged over the two directions."""
    return (s.s11 + s.s22) / 2, (s.s21 + s.s12) / 2


def invert(r: ComplexArray, t: ComplexArray) -> tuple[ComplexArray, ComplexArray]:
    """Impedance and principal value of ``gamma * thickness`` (Nicolson, Ross and Weir).

    Reversing the sign of the impedance also reverses the propagation, and both describe the same
    slab. The physical sign has power flowing away from the source and decaying on the way;
    whichever of the two is larger decides.
    """
    with np.errstate(all="ignore"):
        z = np.sqrt(((1 + r) ** 2 - t**2) / ((1 - r) ** 2 - t**2))
        step = t / (1 - r * (z - 1) / (z + 1))
        loss, flow = -np.log(np.abs(step)), z.real / np.abs(z)
        backwards = np.where(np.abs(loss) > np.abs(flow), loss, flow) < 0
        z = np.where(backwards, -z, z)
        step = np.where(backwards, 1 / step, step)
        return z, -np.log(step)


def _solve(r: ComplexArray, t: ComplexArray) -> _Slab:
    z, decay = invert(r, t)
    good = np.isfinite(decay)
    turns = np.zeros(r.size)
    if good.any():
        phase = decay.imag[good]
        turns[good] = np.round((np.unwrap(phase) - phase) / (2 * np.pi))
    return _Slab(z, decay + 2j * np.pi * turns, turns)


def _index(f: FloatArray, gamma: ComplexArray, eps: ComplexArray, mu: ComplexArray) -> ComplexArray:
    """Root of ``eps mu`` that goes the same way as the wave along the slab."""
    with np.errstate(all="ignore"):
        n = np.sqrt(eps * mu)
        along = gamma / (1j * wavenumber(f))
        same = (n * along.conj()).real
        flip = np.where(np.abs(same) > 1e-9 * np.abs(n * along), same < 0, n.imag > 0)
        return np.where(flip, -n, n)


def _branch_range(decay: ComplexArray, f: FloatArray, thickness: float) -> range:
    """Branches whose index at mid-band stays within ``MAX_INDEX``, and always -1, 0 and 1."""
    phase = decay.imag[np.isfinite(decay)]
    middle = float(np.median(phase)) / (2 * np.pi) if phase.size else 0.0
    reach = MAX_INDEX * float(np.median(f)) * thickness / C0
    return range(min(-1, math.ceil(-reach - middle)), max(1, math.floor(reach - middle)) + 1)


def _check(thickness: float, errors: Errors, period: float | None) -> None:
    if not (math.isfinite(thickness) and thickness > 0):
        raise ValueError(f"thickness must be positive, in metres, got {thickness}")
    if period is not None and not (math.isfinite(period) and period > 0):
        raise ValueError(f"period must be positive, in metres, got {period}")
    if min(errors.noise, errors.thickness, errors.planes) < 0:
        raise ValueError("standard deviations must not be negative")


def _decide(
    candidates: list[Candidate],
    branch: int | None,
    second: RetrievalResult | None,
) -> tuple[int | None, str]:
    """Choose a branch and say why."""
    if branch is not None:
        for i, c in enumerate(candidates):
            if c.branch == branch:
                return i, f"Branch {branch} chosen by the caller."
        raise ValueError(f"no branch {branch}; candidates are {[c.branch for c in candidates]}")
    if second is not None:
        found = diagnostics.match(candidates, second)
        if found is not None:
            return found, "The only branch whose material fits both thicknesses."
        return None, "No single branch fits both thicknesses."
    chosen = pick([(c.turns_off, c.turns_error) for c in candidates])
    if chosen is None:
        return None, "The band, noise or dispersion does not single out one phase branch."
    c = candidates[chosen]
    return chosen, (
        f"The index follows from the absorption in the band to within {abs(c.turns_off):.2f} "
        f"turns (standard error {c.turns_error:.2f}). This assumes no strong absorption just "
        "outside the band."
    )


def retrieve(
    sparams: SParameters,
    thickness: float,
    *,
    period: float | None = None,
    second: tuple[SParameters, float] | None = None,
    branch: int | None = None,
    noise: float = 0.0,
    thickness_std: float = 0.0,
    plane_std: float = 0.0,
    reflection_sign_verified: bool = False,
) -> RetrievalResult:
    """Permittivity and permeability of a slab, both unknown.

    Parameters
    ----------
    sparams
        S-parameters referred to the two faces of the slab.
    thickness
        Thickness in metres.
    period
        Size of the unit cell in metres, for a structured sample. Leave it out for a
        homogeneous one. A structured sample needs ``second`` to be called a local material.
    second
        S-parameters and thickness of another sample of the same material.
    branch
        Number of extra turns of phase, to override the choice.
    noise, thickness_std, plane_std
        Standard deviations: of each real and imaginary part of S, of the thickness, and of the
        position of each reference plane.
    reflection_sign_verified
        Set this when a short circuit is known to read -1. It silences the check for a reversed
        sign, which a dielectric and a purely magnetic slab trigger alike.
    """
    errors = Errors(noise, thickness_std, plane_std)
    _check(thickness, errors, period)
    f, fixture = sparams.frequency, sparams.fixture
    r, t = mean_response(sparams)
    slab = _solve(r, t)
    spread, stds = propagate(sparams, thickness, slab.turns, errors, invert)
    candidates = []
    for m in _branch_range(slab.decay, f, thickness):
        gamma = (slab.decay + 2j * np.pi * m) / thickness
        with np.errstate(all="ignore"):
            eps, mu = fixture.material(f, gamma, slab.impedance)
        candidates.append(_candidate(sparams, thickness, m, gamma, slab.impedance, eps, mu, spread))
    other = None if second is None else retrieve(second[0], second[1], branch=0)
    chosen, reason = _decide(candidates, branch, other)
    options = _options(errors, period, second)
    result = RetrievalResult(
        sparams,
        thickness,
        "general",
        tuple(candidates),
        chosen,
        reason,
        (),
        options,
        tuple(stds(c.branch) for c in candidates),
    )
    findings = diagnostics.examine(result, period, other, errors)
    if not reflection_sign_verified:
        findings += _sign_check(result)
    return _with(result, findings)


def retrieve_nonmagnetic(
    sparams: SParameters,
    thickness: float,
    *,
    period: float | None = None,
    second: tuple[SParameters, float] | None = None,
    branch: int | None = None,
    noise: float = 0.0,
    thickness_std: float = 0.0,
    plane_std: float = 0.0,
) -> RetrievalResult:
    """Permittivity of a slab with permeability one, by least squares at each frequency.

    It stays accurate where the slab is half a wavelength thick, and the impedance helps to
    choose the branch. The parameters are those of ``retrieve``.
    """
    errors = Errors(noise, thickness_std, plane_std)
    _check(thickness, errors, period)
    f, fixture = sparams.frequency, sparams.fixture
    r, t = mean_response(sparams)
    slab = _solve(r, t)
    one = np.ones(f.size, dtype=np.complex128)
    kt = fixture.transverse_wavenumber(f)
    found: list[Candidate] = []
    middle = float(np.nanmedian(slab.decay.imag)) if np.isfinite(slab.decay).any() else 0.0
    for m in _branch_range(slab.decay, f, thickness):
        if m != 0 and middle + 2 * np.pi * m < 0:
            continue  # the same permittivity as a forward wave
        gamma = (slab.decay + 2j * np.pi * m) / thickness
        eps = _least_squares(fixture, f, thickness, (kt**2 - gamma**2) / wavenumber(f) ** 2, r, t)
        gamma = fixture.gamma(f, eps, one)
        z = fixture.impedance(f, gamma, eps, one)
        std = propagate_nonmagnetic(sparams, thickness, eps, errors)
        spread = np.abs(std.real) / (2 * np.sqrt(np.abs(eps)) + 1e-12)
        found.append(_candidate(sparams, thickness, m, gamma, z, eps, one, spread))
    # Starts from different branches can end in the same solution; keep its best version.
    candidates: list[Candidate] = []
    for c in sorted(found, key=lambda c: c.misfit):
        apart = [np.nanmedian(np.abs(c.gamma - k.gamma)) * thickness for k in candidates]
        if all(x > np.pi / 2 for x in apart):
            candidates.append(c)
    candidates.sort(key=lambda c: c.branch)
    stds = []
    for c in candidates:
        std = propagate_nonmagnetic(sparams, thickness, c.epsilon, errors)
        stds.append((std, np.zeros_like(std)))
    other = None if second is None else retrieve_nonmagnetic(second[0], second[1])
    fits = np.array([c.misfit for c in candidates])
    order = np.argsort(fits)
    if branch is None and (len(fits) == 1 or fits[order[0]] < fits[order[1]] / 3):
        chosen: int | None = int(order[0])
        reason = "With permeability one, only this branch gives the measured reflection."
    else:
        chosen, reason = _decide(candidates, branch, other)
    result = RetrievalResult(
        sparams,
        thickness,
        "nonmagnetic",
        tuple(candidates),
        chosen,
        reason,
        (),
        _options(errors, period, second),
        tuple(stds),
    )
    return _with(result, diagnostics.examine(result, period, other, errors))


def _least_squares(
    fixture: Fixture,
    f: FloatArray,
    thickness: float,
    start: ComplexArray,
    r: ComplexArray,
    t: ComplexArray,
) -> ComplexArray:
    """Permittivity that best gives ``r`` and ``t`` at each frequency, by damped Gauss-Newton."""
    one = np.ones(f.size, dtype=np.complex128)

    def model(eps: ComplexArray) -> ComplexArray:
        gamma = fixture.gamma(f, eps, one)
        z = fixture.impedance(f, gamma, eps, one)
        return np.stack(slab_scattering(gamma, z, thickness))

    data = np.stack([r, t])
    eps = np.where(np.isfinite(start), start, 2.0)
    with np.errstate(all="ignore"):
        now = np.sum(np.abs(model(eps) - data) ** 2, axis=0)
        damping = np.zeros(f.size)
        for _ in range(60):
            h = 1e-6 * (1 + np.abs(eps))
            slope = (model(eps + h) - model(eps - h)) / (2 * h)
            size = np.sum(np.abs(slope) ** 2, axis=0)
            pull = np.sum(slope.conj() * (data - model(eps)), axis=0)
            trial = eps + pull / (size * (1 + damping) + 1e-300)
            new = np.sum(np.abs(model(trial) - data) ** 2, axis=0)
            better = new < now
            moved = np.where(better, np.abs(trial - eps), 0.0)
            eps, now = np.where(better, trial, eps), np.where(better, new, now)
            damping = np.where(better, damping / 4, 4 * damping + 0.1)
            if np.all((moved < 1e-13 * np.abs(eps)) & (better | (damping > 1e6) | (now < 1e-30))):
                break
    return np.asarray(eps, dtype=np.complex128)


def _candidate(
    sparams: SParameters,
    thickness: float,
    branch: int,
    gamma: ComplexArray,
    z: ComplexArray,
    eps: ComplexArray,
    mu: ComplexArray,
    spread: FloatArray,
) -> Candidate:
    f = sparams.frequency
    n = _index(f, gamma, eps, mu)
    good = np.isfinite(n) & np.isfinite(spread)
    off, error = float("nan"), float("inf")
    if good.sum() >= 4:
        off, error = turns_off(f[good], n[good], thickness, spread[good])
    r, t = mean_response(sparams)
    with np.errstate(all="ignore"):
        r_fit, t_fit = slab_scattering(gamma, z, thickness)
        gap = np.abs(r_fit - r) ** 2 + np.abs(t_fit - t) ** 2
    misfit = float(np.sqrt(np.nanmean(gap))) if np.isfinite(gap).any() else float("nan")
    return Candidate(branch, gamma, z, eps, mu, n, off, error, misfit)


def _sign_check(result: RetrievalResult) -> list[Finding]:
    """Report data that a reversed sign of the reflection would turn into a plain dielectric."""
    if result.chosen is None:
        return []
    flipped = retrieve(
        result.sparams.negate_reflection(), result.thickness, reflection_sign_verified=True
    )
    if flipped.chosen is None:
        return []
    good = np.isfinite(result.mu) & np.isfinite(flipped.mu)
    if not good.any():
        return []
    here = float(np.median(np.abs(result.mu[good] - 1)))
    there = float(np.median(np.abs(flipped.mu[good] - 1)))
    if here < 0.3 or there > 0.1:
        return []
    eps = complex(np.median(flipped.epsilon[good].real), np.median(flipped.epsilon[good].imag))
    return [
        Finding(
            "REFLECTION_SIGN",
            f"With the sign of S11 and S22 reversed, this is a nonmagnetic slab of permittivity "
            f"{eps:.3g}. If the sample is not magnetic, apply negate_reflection(). If a short "
            "circuit is known to read -1, pass reflection_sign_verified=True.",
            Verdict.UNDERDETERMINED,
        )
    ]


def _options(
    errors: Errors, period: float | None, second: tuple[SParameters, float] | None
) -> dict[str, Any]:
    return {
        "noise": errors.noise,
        "thickness_std": errors.thickness,
        "plane_std": errors.planes,
        "period": period,
        "second_thickness": None if second is None else second[1],
    }


def _with(result: RetrievalResult, findings: list[Finding]) -> RetrievalResult:
    return replace(result, findings=tuple(findings))
