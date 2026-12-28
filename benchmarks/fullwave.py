"""Curves computed by field solvers, stored in tests/data/fullwave."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import AAA

from metaretrieval import TEM, SParameters
from metaretrieval.interop.edgefem import from_sweep

DATA = Path(__file__).parents[1] / "tests" / "data" / "fullwave"


@dataclass(frozen=True)
class Slab:
    """A homogeneous slab solved by EdgeFEM."""

    sparams: SParameters
    thickness: float
    epsilon: complex
    mu: complex

    @property
    def values(self) -> tuple[complex, complex]:
        """Permittivity and permeability given to the solver."""
        return self.epsilon, self.mu


def _matrix(data: dict[str, Any]) -> np.ndarray:
    return np.array(data["re"]) + 1j * np.array(data["im"])


def slabs() -> list[Slab]:
    """Slabs of several materials on a 1 mm mesh."""
    data = json.loads((DATA / "slabs-edgefem.json").read_text(encoding="utf-8"))
    air = tuple(1e-3 * x for x in data["air_mm"])
    out = []
    for case in data["cases"]:
        s = from_sweep(np.array(data["frequency_ghz"]) * 1e9, _matrix(case["s"]), air=air)
        eps, mu = complex(*case["epsilon"]), complex(*case["mu"])
        out.append(Slab(s, 1e-3 * data["thickness_mm"], eps, mu))
    return out


def cell(solver: str, wire: str, cells: int = 1) -> SParameters:
    """S-parameters of the loop and wire cell, referred to the faces of the slab."""
    name = f"loop-{wire}{'' if cells == 1 else f'-{cells}'}-{solver}.json"
    data = json.loads((DATA / name).read_text(encoding="utf-8"))
    f = np.array(data["frequency_ghz"]) * 1e9
    return SParameters(f, _matrix(data["s"]), TEM(), source=data["solver"])


def dip(s: SParameters, low: float = 5.7e9, high: float = 7.4e9) -> float:
    """Frequency of least transmission, from a rational function through the points."""
    f = s.frequency / 1e9
    near = (f >= low / 1e9 - 0.3) & (f <= high / 1e9 + 0.3)
    curve = AAA(f[near], s.s21[near], rtol=1e-4)
    x = np.linspace(low / 1e9, high / 1e9, 3401)
    return float(1e9 * x[np.argmin(np.abs(curve(x)))])
