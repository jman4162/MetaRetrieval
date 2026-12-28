"""Joint fit of a slab: its material, reference planes, thickness and reflection sign."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from metaretrieval.conventions import FloatArray
from metaretrieval.diagnostics import MISFIT
from metaretrieval.forward import slab_scattering
from metaretrieval.materials import LIMIT, POLES, Dispersion, evaluate, fit_dispersion, pack, unpack
from metaretrieval.result import ORDER, Finding, Verdict
from metaretrieval.retrieval import retrieve, retrieve_nonmagnetic
from metaretrieval.sparams import SParameters

_STARTS = (1.5, 2.5, 4.0, 6.5, 10.0, 15.0)
SCALE = 1e-3  # plane offsets are fitted in millimetres


@dataclass(frozen=True, eq=False)
class FitResult:
    """Fitted slab.

    ``planes`` are the lengths of air in metres between each reference plane and the sample;
    ``reflection_sign`` is -1 when S11 and S22 fit only with their sign reversed. ``std`` holds
    one standard deviation of each fitted number, from the scatter of the data.
    """

    sparams: SParameters
    epsilon: Dispersion
    mu: Dispersion
    thickness: float
    planes: tuple[float, float]
    reflection_sign: int
    rms: float
    rms_other_sign: float
    std: dict[str, float]
    findings: tuple[Finding, ...]

    @property
    def verdict(self) -> Verdict:
        """Worst verdict among the findings."""
        worst = max((ORDER.index(f.verdict) for f in self.findings), default=0)
        return ORDER[worst]

    def corrected(self) -> SParameters:
        """Return the data with the fitted sign and reference planes applied and recorded."""
        s = self.sparams.negate_reflection() if self.reflection_sign < 0 else self.sparams
        return s if self.planes == (0.0, 0.0) else s.shift_planes(*self.planes)

    def model(self) -> SParameters:
        """S-parameters of the fitted slab, as the instrument would have reported them."""
        s = _model(self.sparams, self.epsilon, self.mu, self.thickness)
        out = s.shift_planes(-self.planes[0], -self.planes[1])
        return out.negate_reflection() if self.reflection_sign < 0 else out

    def to_dict(self) -> dict[str, Any]:
        """Everything but the data, as plain numbers and strings."""
        return {
            "schema": "metaretrieval.fit/1",
            "convention": "exp(+jwt)",
            "source": self.sparams.source,
            "fixture": self.sparams.fixture.to_dict(),
            "epsilon": self.epsilon.to_dict(),
            "mu": self.mu.to_dict(),
            "thickness_m": self.thickness,
            "planes_m": list(self.planes),
            "reflection_sign": self.reflection_sign,
            "rms": self.rms,
            "rms_other_sign": self.rms_other_sign,
            "std": self.std,
            "verdict": str(self.verdict),
            "findings": [
                {"code": f.code, "message": f.message, "verdict": str(f.verdict)}
                for f in self.findings
            ],
        }


def _model(s: SParameters, eps: Dispersion, mu: Dispersion, thickness: float) -> SParameters:
    f, fixture = s.frequency, s.fixture
    e, m = evaluate(eps, f), evaluate(mu, f)
    gamma = fixture.gamma(f, e, m)
    r, t = slab_scattering(gamma, fixture.impedance(f, gamma, e, m), thickness)
    out = np.stack([np.stack([r, t], axis=-1), np.stack([t, r], axis=-1)], axis=-1)
    return SParameters(f, out, fixture, source="fitted slab")


@dataclass(frozen=True)
class _Problem:
    """Maps a vector of fit parameters to a slab, and a slab to residuals."""

    s: SParameters
    thickness: float
    thickness_std: float
    epsilon_poles: tuple[str, ...]
    mu_poles: tuple[str, ...] | None
    planes: bool
    sign: int

    @property
    def middle(self) -> float:
        f = self.s.frequency
        return float(np.sqrt(f[0] * f[-1]))

    @property
    def names(self) -> list[str]:
        out = ["epsilon_real", *_pole_names("epsilon", self.epsilon_poles), "epsilon_loss"]
        if self.mu_poles is not None:
            out += ["mu_real", *_pole_names("mu", self.mu_poles), "mu_loss"]
        if self.planes:
            out += ["plane1", "plane2"]
        return out + (["thickness"] if self.thickness_std > 0 else [])

    def parts(self, x: FloatArray) -> tuple[Dispersion, Dispersion, tuple[float, float], float]:
        size = 1 + _count(self.epsilon_poles)
        eps, at = self._material(x[: size + 1], self.epsilon_poles), size + 1
        mu = Dispersion(1.0)
        if self.mu_poles is not None:
            size = 1 + _count(self.mu_poles)
            mu, at = self._material(x[at : at + size + 1], self.mu_poles), at + size + 1
        planes = (0.0, 0.0)
        if self.planes:
            planes, at = (float(x[at]) * SCALE, float(x[at + 1]) * SCALE), at + 2
        d = self.thickness
        if self.thickness_std > 0:
            d += float(x[at]) * self.thickness_std
        return eps, mu, planes, d

    def _material(self, x: FloatArray, poles: tuple[str, ...]) -> Dispersion:
        model = unpack(x[:-1], poles, self.middle)
        return Dispersion(complex(model.background.real, -float(x[-1])), model.poles)

    def residual(self, x: FloatArray) -> FloatArray:
        eps, mu, planes, d = self.parts(x)
        with np.errstate(all="ignore"):
            model = _model(self.s, eps, mu, d).shift_planes(-planes[0], -planes[1]).s
        model = np.where(np.isfinite(model), model, 10.0)
        gap = (model * np.array([[self.sign, 1], [1, self.sign]]) - self.s.s).ravel()
        prior = [x[-1] * self._typical] if self.thickness_std > 0 else []
        return np.concatenate([gap.real, gap.imag, prior])

    @property
    def _typical(self) -> float:
        """Weight of the thickness prior: a nominal error of S."""
        return 1e-3

    def start(self, eps: Dispersion, mu: Dispersion, planes: tuple[float, float]) -> FloatArray:
        out = [*pack(eps, self.middle), -complex(eps.background).imag]
        if self.mu_poles is not None:
            out += [*pack(mu, self.middle), -complex(mu.background).imag]
        if self.planes:
            out += [planes[0] / SCALE, planes[1] / SCALE]
        return np.array(out + ([0.0] if self.thickness_std > 0 else []))

    def solve(self, start: FloatArray) -> OptimizeResult:
        limit = np.array([LIMIT if "_log_" in name else np.inf for name in self.names])
        start = np.clip(start, -0.99 * limit, 0.99 * limit)
        bounds = (-limit, limit)
        return least_squares(self.residual, start, bounds=bounds, x_scale="jac", xtol=1e-14)


def _count(poles: Sequence[str]) -> int:
    return sum(2 if p in ("debye", "drude") else 3 for p in poles)


def _pole_names(prefix: str, poles: Sequence[str]) -> list[str]:
    labels = {
        "debye": ("log_strength", "log_tau"),
        "drude": ("log_plasma", "log_gamma"),
        "lorentz": ("log_strength", "log_f0", "log_gamma"),
        "split_ring": ("log_fill", "log_f0", "log_gamma"),
    }
    return [f"{prefix}_{p}{i}_{label}" for i, p in enumerate(poles) for label in labels[p]]


def fit(
    sparams: SParameters,
    thickness: float,
    *,
    epsilon_poles: Sequence[str] = (),
    mu_poles: Sequence[str] | None = None,
    planes: bool = True,
    thickness_std: float = 0.0,
) -> FitResult:
    """Fit one material to the whole band, together with the errors of the measurement.

    Parameters
    ----------
    sparams
        S-parameters as measured.
    thickness
        Thickness in metres. It is fitted only when ``thickness_std`` is given.
    epsilon_poles, mu_poles
        Dispersion terms: ``"debye"``, ``"drude"``, ``"lorentz"``, ``"split_ring"``. An empty
        tuple means a constant. With ``mu_poles=None`` the permeability is one.
    planes
        Fit the length of air between each reference plane and the sample.
    thickness_std
        Standard deviation of the thickness in metres.

    Both signs of the reflection are tried. The data are not changed; ``corrected()`` of the
    result applies what was found.
    """
    if not (math.isfinite(thickness) and thickness > 0):
        raise ValueError(f"thickness must be positive, in metres, got {thickness}")
    if thickness_std < 0:
        raise ValueError("thickness_std must not be negative")
    e_poles, m_poles = tuple(epsilon_poles), None if mu_poles is None else tuple(mu_poles)
    unknown = [p for p in (*e_poles, *(m_poles or ())) if p not in POLES]
    if unknown:
        raise ValueError(f"unknown poles {unknown}; known: {', '.join(POLES)}")
    if not np.all(np.isfinite(sparams.s)):
        raise ValueError("S contains NaN or infinity; select() a clean band first")

    solved: dict[int, tuple[_Problem, OptimizeResult]] = {}
    for sign in (1, -1):
        problem = _Problem(sparams, thickness, thickness_std, e_poles, m_poles, planes, sign)
        if 8 * sparams.frequency.size <= len(problem.names):
            raise ValueError("too few points for this many parameters")
        solved[sign] = problem, _solve(problem)
    rms = {
        sign: float(np.sqrt(np.mean(p.residual(found.x)[: sparams.s.size * 2] ** 2) * 2))
        for sign, (p, found) in solved.items()
    }
    sign = 1 if rms[1] <= rms[-1] else -1
    problem, found = solved[sign]
    eps, mu, offsets, d = problem.parts(found.x)
    std, singular = _spread(problem, found)
    findings = []
    if sign < 0:
        findings.append(
            Finding(
                "REFLECTION_SIGN",
                f"The data fit with rms {rms[-1]:.4f} when the sign of S11 and S22 is reversed, "
                f"and {rms[1]:.4f} as recorded.",
                Verdict.UNDERDETERMINED if m_poles is not None else Verdict.EFFECTIVE_SLAB_ONLY,
            )
        )
    if rms[sign] > MISFIT:
        findings.append(
            Finding(
                "POOR_FIT",
                f"The best slab leaves an rms difference of {rms[sign]:.3f} in S, more than "
                f"{MISFIT:g}. Its values should not be used.",
                Verdict.INCONSISTENT_DATA,
            )
        )
    if singular:
        findings.append(
            Finding(
                "FREE_PARAMETERS",
                "Some fitted numbers can change together without changing S. Fix one of them or "
                "use a wider band.",
                Verdict.UNDERDETERMINED,
            )
        )
    f = sparams.frequency
    if np.any(eps(f).imag > 0.02 * np.abs(eps(f))) or np.any(mu(f).imag > 0.02 * np.abs(mu(f))):
        findings.append(
            Finding("GAIN", "The fitted material shows gain.", Verdict.EFFECTIVE_SLAB_ONLY)
        )
    return FitResult(
        sparams, eps, mu, d, offsets, sign, rms[sign], rms[-sign], std, tuple(findings)
    )


def _solve(problem: _Problem) -> OptimizeResult:
    """Fit constants first, from several starts, then add the poles."""
    simple = _Problem(
        problem.s,
        problem.thickness,
        problem.thickness_std,
        (),
        None if problem.mu_poles is None else (),
        problem.planes,
        problem.sign,
    )
    tries = [
        simple.solve(simple.start(Dispersion(eps - 0.01j), Dispersion(1.0), (0.0, 0.0)))
        for eps in _STARTS
    ]
    best = min(tries, key=lambda found: found.cost)
    if not problem.epsilon_poles and not problem.mu_poles:
        return best
    eps, mu, planes, d = simple.parts(best.x)
    s = problem.s if problem.sign > 0 else problem.s.negate_reflection()
    starts = [(eps, mu, planes)]
    for offsets in {planes, (0.0, 0.0)}:
        moved = s.shift_planes(*offsets)
        if problem.mu_poles is None:
            point = retrieve_nonmagnetic(moved, d)
        else:
            point = retrieve(moved, d, reflection_sign_verified=True)
        i = point.chosen if point.chosen is not None else 0
        c = point.candidates[i]
        good = np.isfinite(c.epsilon) & np.isfinite(c.mu)
        f = problem.s.frequency[good]
        eps0 = fit_dispersion(f, c.epsilon[good], problem.epsilon_poles).model
        mu0 = fit_dispersion(f, c.mu[good], problem.mu_poles or ()).model
        starts.append((eps0, mu0, offsets))
    found = []
    for eps0, mu0, offsets in starts:
        x = problem.start(eps0, mu0, offsets)
        if x.size == len(problem.names):
            found.append(problem.solve(x))
    return min(found, key=lambda one: one.cost)


def _spread(problem: _Problem, found: OptimizeResult) -> tuple[dict[str, float], bool]:
    """Standard deviations from the scatter of the residual, and whether any is unbounded."""
    j = np.asarray(found.jac)
    scale = np.linalg.norm(j, axis=0)
    names = problem.names
    if np.any(scale == 0):
        return dict.fromkeys(names, float("inf")), True
    _, size, v = np.linalg.svd(j / scale, full_matrices=False)
    if size[-1] < 1e-7 * size[0]:
        return dict.fromkeys(names, float("inf")), True
    variance = 2 * found.cost / max(1, j.shape[0] - j.shape[1])
    std = np.sqrt(variance * np.sum((v / size[:, None]) ** 2, axis=0)) / scale
    unit = {"plane1": SCALE, "plane2": SCALE, "thickness": problem.thickness_std}
    return {n: float(x) * unit.get(n, 1.0) for n, x in zip(names, std, strict=True)}, False
