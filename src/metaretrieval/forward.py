"""Scattering of plane layers of any passive isotropic material."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from metaretrieval.conventions import ComplexArray, FloatArray
from metaretrieval.fixtures import Fixture
from metaretrieval.materials import Property, evaluate
from metaretrieval.sparams import SParameters


@dataclass(frozen=True, eq=False)
class Layer:
    """A homogeneous layer: thickness in metres, relative permittivity and permeability."""

    thickness: float
    epsilon: Property = 1.0
    mu: Property = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.thickness) and self.thickness > 0):
            raise ValueError(f"layer thickness must be positive, got {self.thickness}")


def slab_scattering(
    gamma: ComplexArray, z: ComplexArray, thickness: float | FloatArray
) -> tuple[ComplexArray, ComplexArray]:
    """Reflection and transmission of one slab from its propagation constant and impedance."""
    edge = (z - 1) / (z + 1)
    pass_ = np.exp(-gamma * thickness)
    loop = 1 - edge**2 * pass_**2
    return edge * (1 - pass_**2) / loop, (1 - edge**2) * pass_ / loop


class Stack:
    """Layers in air, listed from port 1 to port 2."""

    def __init__(self, layers: Sequence[Layer]) -> None:
        if not layers:
            raise ValueError("a stack needs at least one layer")
        self.layers = tuple(layers)

    @property
    def thickness(self) -> float:
        """Total thickness in metres."""
        return sum(layer.thickness for layer in self.layers)

    def scattering(self, frequency: ArrayLike, fixture: Fixture) -> SParameters:
        """Two-port S-parameters referred to the outer faces.

        Scattering matrices are cascaded, so thick absorbing layers do not overflow.
        """
        f = np.atleast_1d(np.asarray(frequency, dtype=np.float64))
        total: tuple[ComplexArray, ComplexArray, ComplexArray] | None = None
        for layer in self.layers:
            eps, mu = evaluate(layer.epsilon, f), evaluate(layer.mu, f)
            if np.any(eps.imag > 0) or np.any(mu.imag > 0):
                raise ValueError("Im(epsilon) or Im(mu) > 0 is gain for exp(+jwt)")
            gamma = fixture.gamma(f, eps, mu)
            r, t = slab_scattering(gamma, fixture.impedance(f, gamma, eps, mu), layer.thickness)
            if total is None:
                total = r, t, r
                continue
            front, through, back = total
            loop = 1 / (1 - back * r)
            total = front + through**2 * r * loop, through * t * loop, r + t**2 * back * loop
        assert total is not None
        s = np.empty((f.size, 2, 2), dtype=np.complex128)
        s[:, 0, 0], s[:, 1, 0], s[:, 1, 1] = total
        s[:, 0, 1] = s[:, 1, 0]
        return SParameters(f, s, fixture, source="layer model")
