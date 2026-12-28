"""How often does ``retrieve`` choose a wrong branch? Random slabs with known answers.

    python benchmarks/branches.py 8000 [first seed]

A case is wrong when a branch was chosen, the verdict lets at least a tenth of the band be used,
and the phase is off by a turn. ``flagged`` means a branch was chosen but the verdict rejects the
numbers.
"""

from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np

from metaretrieval import (
    TEM,
    Debye,
    Dispersion,
    Drude,
    Layer,
    Lorentz,
    RectangularWaveguide,
    SParameters,
    SplitRing,
    Stack,
    Verdict,
    retrieve,
)
from metaretrieval.conventions import C0

F0 = 10e9
USABLE = (Verdict.LOCAL_MODEL_SUPPORTED, Verdict.EFFECTIVE_SLAB_ONLY)
Rng = np.random.Generator


@dataclass(frozen=True)
class Band:
    """Lowest and highest frequency in hertz."""

    low: float
    high: float


@dataclass(frozen=True)
class Kind:
    """A family of materials, and the share of cases that must get an answer."""

    material: Callable[[Rng, Band], tuple[Dispersion, Dispersion]]
    answered: float


def _log(rng: Rng, low: float, high: float) -> float:
    return float(10 ** rng.uniform(low, high))


def _low_loss(rng: Rng, value: float) -> Dispersion:
    return Dispersion(value * (1 - 1j * _log(rng, -4, -1.5)))


def _base(rng: Rng) -> float:
    return float(rng.uniform(1.5, 10))


def _ring(rng: Rng, band: Band) -> Dispersion:
    ring = SplitRing(
        rng.uniform(0.03, 0.3), rng.uniform(band.low, band.high), F0 * _log(rng, -2, -0.7)
    )
    return Dispersion(1.0, (ring,))


def _outside(rng: Rng, band: Band, reach: float) -> float:
    return float(
        rng.choice([band.low / rng.uniform(1.03, reach), band.high * rng.uniform(1.03, reach)])
    )


ONE = Dispersion(1.0)


def _constant(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    return _low_loss(rng, _base(rng)), ONE


def _loss_tangent(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    return Dispersion(_base(rng) * (1 - 1j * _log(rng, -2, -0.3))), ONE


def _debye(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    term = Debye(rng.uniform(0.5, 8), 1 / (2 * np.pi * F0 * _log(rng, -1, 1)))
    return Dispersion(_base(rng), (term,)), ONE


def _drude(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    return Dispersion(_base(rng), (Drude(F0 * rng.uniform(0.2, 2), F0 * _log(rng, -2, 0.3)),)), ONE


def _lorentz_inside(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    term = Lorentz(rng.uniform(0.1, 2), rng.uniform(band.low, band.high), F0 * _log(rng, -2, -0.7))
    return Dispersion(_base(rng), (term,)), ONE


def _lorentz_outside(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    term = Lorentz(rng.uniform(0.1, 2), _outside(rng, band, 1.6), F0 * _log(rng, -2, -0.7))
    return Dispersion(_base(rng), (term,)), ONE


def _split_ring(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    return Dispersion(_base(rng)), _ring(rng, band)


def _magnetic(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    return _low_loss(rng, _base(rng)), _low_loss(rng, _log(rng, 0.01, 0.6))


def _absorber(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    term = Lorentz(rng.uniform(0.3, 3), F0 * _log(rng, -1, 0.5), F0 * _log(rng, -0.5, 0.5))
    return _debye(rng, band)[0], Dispersion(1.0, (term,))


def _both_outside(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    term = Lorentz(rng.uniform(0.1, 1.5), _outside(rng, band, 1.8), F0 * _log(rng, -2, -0.7))
    return _drude(rng, band)[0], Dispersion(1.0, (term,))


def _negative(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    wires = Dispersion(1.0, (Drude(F0 * rng.uniform(1.2, 3), F0 * _log(rng, -2, -1)),))
    return wires, _ring(rng, band)


def _shifted(rng: Rng, band: Band) -> tuple[Dispersion, Dispersion]:
    return _low_loss(rng, _base(rng)), _ring(rng, band) if rng.random() < 0.5 else ONE


KINDS = {
    "constant": Kind(_constant, 0.7),
    "loss tangent": Kind(_loss_tangent, 0.7),
    "Debye": Kind(_debye, 0.6),
    "Drude": Kind(_drude, 0.7),
    "Lorentz in band": Kind(_lorentz_inside, 0.25),
    "Lorentz outside": Kind(_lorentz_outside, 0.6),
    "split ring": Kind(_split_ring, 0.15),
    "constant magnetic": Kind(_magnetic, 0.3),
    "absorber": Kind(_absorber, 0.25),
    "both lossy outside": Kind(_both_outside, 0.15),
    "wires and rings": Kind(_negative, 0.1),
    "planes shifted": Kind(_shifted, 0.15),
    "layered cell": Kind(_constant, 0.3),
}


def _layered(rng: Rng, f: np.ndarray) -> tuple[SParameters, float, np.ndarray]:
    """A symmetric cell of two materials, whose phase is followed up from low frequency."""
    d, share = _log(rng, -3, np.log10(15e-3)), rng.uniform(0.1, 0.9)
    skin = Layer(d * share / 2, _low_loss(rng, rng.uniform(1.5, 12)))
    core = Layer(d * (1 - share), _low_loss(rng, rng.uniform(1.5, 12)), rng.uniform(1, 2))
    dense = np.concatenate([np.linspace(F0 / 200, f[0], 1500)[:-1], f])
    s = Stack([skin, core, skin]).scattering(dense, TEM())
    lowest = retrieve(s, d, branch=0).best.gamma.imag * d
    phase = np.unwrap(lowest)[-f.size :]
    return SParameters(f, s.s[-f.size :], s.fixture), d, phase


def outcome(seed: int, kind: str) -> str:
    """Retrieve one random slab: right, wrong, ambiguous or flagged."""
    rng = np.random.default_rng([list(KINDS).index(kind), seed])
    width = _log(rng, np.log10(0.05), np.log10(1.6))
    band = Band(F0 / np.sqrt(1 + width), F0 * np.sqrt(1 + width))
    f = np.linspace(band.low, band.high, int(rng.choice([51, 101, 201])))
    if kind == "layered cell":
        s, d, phase = _layered(rng, f)
    else:
        eps, mu = KINDS[kind].material(rng, band)
        d = _log(rng, -3, np.log10(60e-3))
        guide = RectangularWaveguide(C0 / 2 / (band.low * rng.uniform(0.6, 0.93)))
        fixture = guide if rng.random() < 0.35 else TEM()
        s = Stack([Layer(d, eps, mu)]).scattering(f, fixture)
        phase = fixture.gamma(f, eps(f), mu(f)).imag * d
        if kind == "planes shifted":
            shift = rng.uniform(-7e-4, 7e-4)
            s = s.shift_planes(shift, shift)
    noise = _log(rng, -4, -2)
    error = noise / np.sqrt(2) * (rng.normal(size=s.s.shape) + 1j * rng.normal(size=s.s.shape))
    result = retrieve(SParameters(f, s.s + error, s.fixture), d, noise=noise)
    if result.chosen is None:
        return "ambiguous"
    usable = result.verdict_mask(*USABLE)
    if usable.mean() < 0.1:
        return "flagged"
    turns = np.median((result.best.gamma.imag * d - phase)[usable]) / (2 * np.pi)
    return "right" if abs(turns) < 0.5 else "wrong"


def main() -> None:
    """Print a table of outcomes for each kind of material."""
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    each = total // len(KINDS)
    seeds = range(first, first + each)
    columns = ("right", "ambiguous", "flagged", "wrong")
    print(f"| {'material':20} | " + " | ".join(columns) + " |")
    print("|---|" + "--:|" * len(columns))
    pooled: Counter[str] = Counter()
    with ProcessPoolExecutor(8) as pool:
        for kind in KINDS:
            count = Counter(pool.map(partial(outcome, kind=kind), seeds, chunksize=25))
            pooled += count
            print(f"| {kind:20} | " + " | ".join(str(count[c]) for c in columns) + " |", flush=True)
    print(f"| {'all':20} | " + " | ".join(str(pooled[c]) for c in columns) + " |")
    answers = pooled["right"] + pooled["wrong"]
    print(f"\n{pooled['wrong']} of {answers} answers are wrong ({pooled['wrong'] / answers:.2%}).")


if __name__ == "__main__":
    main()
