"""Linear propagation of measurement errors to the retrieved material."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from metaretrieval.conventions import ComplexArray, FloatArray, wavenumber
from metaretrieval.forward import slab_scattering
from metaretrieval.sparams import SParameters

Inverse = Callable[[ComplexArray, ComplexArray], tuple[ComplexArray, ComplexArray]]
Pair = tuple[ComplexArray, ComplexArray]
_STEP = 1e-6
NOMINAL_NOISE = 1e-3  # stands in for an unknown noise when judging the conditioning


@dataclass(frozen=True)
class Errors:
    """Standard deviations of S (each real and imaginary part), thickness and plane positions."""

    noise: float = 0.0
    thickness: float = 0.0
    planes: float = 0.0


def _combine(circular: list[ComplexArray], real: list[ComplexArray]) -> ComplexArray:
    """Add independent errors. A circular one spreads evenly over real and imaginary parts."""
    even = sum((np.abs(x) ** 2 for x in circular), start=np.zeros(circular[0].shape))
    re = np.sqrt(even + sum(x.real**2 for x in real))
    im = np.sqrt(even + sum(x.imag**2 for x in real))
    return np.asarray(re + 1j * im, dtype=np.complex128)


def propagate(
    s: SParameters, thickness: float, turns: FloatArray, errors: Errors, invert: Inverse
) -> tuple[FloatArray, Callable[[int], Pair]]:
    """Spread of the index, and a function from the branch to the spreads of eps and mu."""
    f, fixture = s.frequency, s.fixture
    r, t = (s.s11 + s.s22) / 2, (s.s21 + s.s12) / 2
    g0 = fixture.air_gamma(f)

    def material(r: ComplexArray, t: ComplexArray, d: float, m: int) -> ComplexArray:
        z, decay = invert(r, t)
        gamma: ComplexArray = np.asarray(
            (decay + 2j * np.pi * (turns + m)) / d, dtype=np.complex128
        )
        return np.stack([*fixture.material(f, gamma, z), gamma / wavenumber(f)])

    def spread(m: int) -> ComplexArray:
        with np.errstate(all="ignore"):
            by_r = (material(r + _STEP, t, thickness, m) - material(r - _STEP, t, thickness, m)) / (
                2 * _STEP
            )
            by_t = (material(r, t + _STEP, thickness, m) - material(r, t - _STEP, thickness, m)) / (
                2 * _STEP
            )
            h = _STEP * thickness
            by_d = (material(r, t, thickness + h, m) - material(r, t, thickness - h, m)) / (2 * h)
            sigma = errors.noise / np.sqrt(2)  # each is the mean of two entries
            return _combine(
                [by_r * sigma, by_t * sigma],
                [
                    by_d * errors.thickness,
                    (by_r * g0 * s.s11 + by_t * g0 * t) * errors.planes,
                    (by_r * g0 * s.s22 + by_t * g0 * t) * errors.planes,
                ],
            )

    along = spread(0)[2]  # gamma / k0 = j n, so the real index is its imaginary part
    return along.imag, lambda m: (spread(m)[0], spread(m)[1])


def propagate_nonmagnetic(
    s: SParameters, thickness: float, eps: ComplexArray, errors: Errors
) -> ComplexArray:
    """Spread of the permittivity found by least squares with permeability one."""
    f, fixture = s.frequency, s.fixture
    one = np.ones(f.size, dtype=np.complex128)
    g0 = fixture.air_gamma(f)
    t = (s.s21 + s.s12) / 2

    def model(eps: ComplexArray, d: float) -> ComplexArray:
        gamma = fixture.gamma(f, eps, one)
        return np.stack(slab_scattering(gamma, fixture.impedance(f, gamma, eps, one), d))

    with np.errstate(all="ignore"):
        slope = (model(eps + _STEP, thickness) - model(eps - _STEP, thickness)) / (2 * _STEP)
        pull = slope.conj() / np.sum(np.abs(slope) ** 2, axis=0)
        h = _STEP * thickness
        by_d = (model(eps, thickness + h) - model(eps, thickness - h)) / (2 * h)
        sigma = errors.noise / np.sqrt(2)
        return _combine(
            [pull[0] * sigma, pull[1] * sigma],
            [
                -np.sum(pull * by_d, axis=0) * errors.thickness,
                (pull[0] * g0 * s.s11 + pull[1] * g0 * t) * errors.planes,
                (pull[0] * g0 * s.s22 + pull[1] * g0 * t) * errors.planes,
            ],
        )
