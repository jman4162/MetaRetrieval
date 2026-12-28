"""Dispersion models for permittivity and permeability, and a fit of them to retrieved data."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from metaretrieval.conventions import ComplexArray, FloatArray


def _complex(value: Any) -> ComplexArray:
    return np.asarray(value, dtype=np.complex128)


@dataclass(frozen=True)
class Pole:
    """One term of a dispersion model."""

    def __call__(self, frequency: FloatArray) -> ComplexArray:
        """Contribution to the relative permittivity or permeability."""
        raise NotImplementedError


# Bound on the logarithm of a pole parameter. A pole the data do not contain runs up to it.
LIMIT = 30.0


@dataclass(frozen=True)
class Debye(Pole):
    """Relaxation: ``strength / (1 + j w tau)``, with ``tau`` in seconds."""

    strength: float
    tau: float

    def __call__(self, frequency: FloatArray) -> ComplexArray:
        """Contribution at each frequency."""
        return _complex(self.strength / (1 + 2j * np.pi * frequency * self.tau))


@dataclass(frozen=True)
class Drude(Pole):
    """Free carriers or a wire medium: ``-fp**2 / (f**2 - j f gamma)``, both in hertz."""

    plasma: float
    gamma: float

    def __call__(self, frequency: FloatArray) -> ComplexArray:
        """Contribution at each frequency."""
        return _complex(-(self.plasma**2) / (frequency**2 - 1j * frequency * self.gamma))


@dataclass(frozen=True)
class Lorentz(Pole):
    """Resonance at ``f0``: ``strength f0**2 / (f0**2 - f**2 + j f gamma)``, in hertz."""

    strength: float
    f0: float
    gamma: float

    def __call__(self, frequency: FloatArray) -> ComplexArray:
        """Contribution at each frequency."""
        return _complex(
            self.strength * self.f0**2 / (self.f0**2 - frequency**2 + 1j * frequency * self.gamma)
        )


@dataclass(frozen=True)
class SplitRing(Pole):
    """Magnetic resonance of loops: ``fill f**2 / (f0**2 - f**2 + j f gamma)``, in hertz."""

    fill: float
    f0: float
    gamma: float

    def __call__(self, frequency: FloatArray) -> ComplexArray:
        """Contribution at each frequency."""
        return _complex(
            self.fill * frequency**2 / (self.f0**2 - frequency**2 + 1j * frequency * self.gamma)
        )


POLES: dict[str, type[Pole]] = {
    "debye": Debye,
    "drude": Drude,
    "lorentz": Lorentz,
    "split_ring": SplitRing,
}


@dataclass(frozen=True)
class Dispersion:
    """A constant plus any number of poles, called with a frequency in hertz."""

    background: complex = 1.0
    poles: tuple[Pole, ...] = ()

    def __call__(self, frequency: ArrayLike) -> ComplexArray:
        """Relative permittivity or permeability at each frequency."""
        f = np.asarray(frequency, dtype=np.float64)
        out = np.full(f.shape, self.background, dtype=np.complex128)
        for pole in self.poles:
            out = out + pole(f)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Plain description for the JSON files."""
        names = {cls: name for name, cls in POLES.items()}
        return {
            "background": [complex(self.background).real, complex(self.background).imag],
            "poles": [
                {"kind": names[type(p)]} | {f.name: getattr(p, f.name) for f in fields(p)}
                for p in self.poles
            ],
        }


Property = complex | Dispersion | ArrayLike


def evaluate(value: Property, frequency: FloatArray) -> ComplexArray:
    """Value of a constant, a dispersion model or an array at each frequency."""
    if isinstance(value, Dispersion):
        return value(frequency)
    out = np.asarray(value, dtype=np.complex128)
    if out.shape not in ((), frequency.shape):
        raise ValueError(f"expected one value or {frequency.shape[0]}, got shape {out.shape}")
    return np.broadcast_to(out, frequency.shape).copy()


@dataclass(frozen=True, eq=False)
class DispersionFit:
    """A fitted model, the values it was fitted to and what is left over."""

    model: Dispersion
    frequency: FloatArray
    values: ComplexArray

    @property
    def residual(self) -> ComplexArray:
        """Data minus model."""
        return self.values - self.model(self.frequency)

    @property
    def rms(self) -> float:
        """Root mean square of the residual magnitude."""
        return float(np.sqrt(np.mean(np.abs(self.residual) ** 2)))


def fit_dispersion(
    frequency: ArrayLike,
    values: ArrayLike,
    poles: Sequence[str] = (),
    std: ArrayLike | None = None,
) -> DispersionFit:
    """Fit a real background and the named poles, all passive, to complex values.

    ``poles`` lists names such as ``("lorentz",)``. ``std`` weights the points: its real part is
    the standard deviation of the real part, its imaginary part that of the imaginary part.
    """
    f = np.asarray(frequency, dtype=np.float64)
    v = np.asarray(values, dtype=np.complex128)
    if f.shape != v.shape or f.ndim != 1:
        raise ValueError("frequency and values must be one-dimensional and equally long")
    unknown = [p for p in poles if p not in POLES]
    if unknown:
        raise ValueError(f"unknown poles {unknown}; known: {', '.join(POLES)}")
    if 2 * f.size <= 1 + 3 * len(poles):
        raise ValueError("too few points for this many poles")
    if std is None:
        weight_re = weight_im = np.ones_like(f)
    else:
        sigma = np.broadcast_to(np.asarray(std, dtype=np.complex128), f.shape)
        weight_re = 1 / np.maximum(sigma.real, 1e-12)
        weight_im = 1 / np.maximum(sigma.imag, 1e-12)
    names = tuple(poles)
    mid = float(np.sqrt(f[0] * f[-1]))

    def cost(x: FloatArray) -> FloatArray:
        gap = unpack(x, names, mid)(f) - v
        return np.concatenate([gap.real * weight_re, gap.imag * weight_im])

    best = None
    for start in _starts(f, v, names, mid):
        lower = [-np.inf] + [-LIMIT] * (len(start) - 1)
        upper = [np.inf] + [LIMIT] * (len(start) - 1)
        found = least_squares(cost, start, bounds=(lower, upper), x_scale="jac")
        if best is None or found.cost < best.cost:
            best = found
    assert best is not None
    return DispersionFit(unpack(best.x, names, mid), f, v)


def unpack(x: FloatArray, poles: Sequence[str], mid: float) -> Dispersion:
    """Model from its fit parameters: the background, then logarithms scaled by ``mid``."""
    terms: list[Pole] = []
    at = 1
    for name in poles:
        if name == "debye":
            terms.append(Debye(np.exp(x[at]), np.exp(x[at + 1]) / (2 * np.pi * mid)))
            at += 2
        elif name == "drude":
            terms.append(Drude(np.exp(x[at]) * mid, np.exp(x[at + 1]) * mid))
            at += 2
        else:
            kind = Lorentz if name == "lorentz" else SplitRing
            strength, f0, gamma = np.exp(x[at : at + 3])
            terms.append(kind(strength, f0 * mid, gamma * mid))
            at += 3
    return Dispersion(float(x[0]), tuple(terms))


def pack(model: Dispersion, mid: float) -> list[float]:
    """Inverse of ``unpack``."""
    out = [float(complex(model.background).real)]
    for pole in model.poles:
        if isinstance(pole, Debye):
            values = [pole.strength, pole.tau * 2 * np.pi * mid]
        elif isinstance(pole, Drude):
            values = [pole.plasma / mid, pole.gamma / mid]
        else:
            strength, f0, gamma = astuple(pole)
            values = [strength, f0 / mid, gamma / mid]
        out += [float(np.log(max(x, 1e-12))) for x in values]
    return out


def _starts(f: FloatArray, v: ComplexArray, poles: Sequence[str], mid: float) -> list[list[float]]:
    """Starting points around the frequency of largest loss."""
    centre = float(np.median(v.real))
    if not poles:
        return [[centre]]
    peak = float(f[np.argmin(v.imag)]) / mid
    span = max(float(np.ptp(v.real)), float(np.ptp(v.imag)), 1e-3)
    out = []
    for shift in (1.0, 0.6, 1.7):
        for width in (0.03, 0.3):
            start = [centre]
            for i, name in enumerate(poles):
                if name == "debye":
                    start += [np.log(span), np.log(width)]
                elif name == "drude":
                    start += [0.0, np.log(width)]
                else:
                    start += [np.log(span * width), np.log(peak * shift * 1.3**i), np.log(width)]
            out.append(start)
    return out
