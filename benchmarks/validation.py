"""Write docs/validation.md: every check of the package, its bar, and whether it is met.

    python benchmarks/validation.py            # writes the page, about a minute
    python benchmarks/validation.py --check    # fails if a check is met or missed unlike on the page

It needs the ``consumers`` packages. The curves of the field solvers and the blind test are read
from stored files; everything else is computed here.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
from branches import KINDS, outcome
from edgecem.layers import Layer as WallLayer
from edgecem.layers import LayerStack
from fullwave import cell, dip, slabs

from metaretrieval import (
    TEM,
    FreeSpace,
    Layer,
    RectangularWaveguide,
    SParameters,
    Stack,
    Verdict,
    fit,
    read_touchstone,
    retrieve,
)

ROOT = Path(__file__).parents[1]
PAGE = ROOT / "docs" / "validation.md"
SLABS = 10_400


@dataclass(frozen=True)
class Check:
    """One row of the page."""

    name: str
    bar: str
    result: str
    met: bool | None  # None: reported without a bar

    def row(self) -> str:
        """Return the row in Markdown."""
        word = {True: "yes", False: "**no**", None: "no bar"}[self.met]
        return f"| {self.name} | {self.bar} | {self.result} | {word} |"


def table(checks: list[Check]) -> str:
    """Markdown table."""
    head = "| Check | Bar | Result | Met |\n|---|---|---|---|\n"
    return head + "\n".join(c.row() for c in checks)


def round_trip() -> Check:
    """Slabs of random passive materials, forward and back."""
    rng = np.random.default_rng(0)
    f = np.linspace(8e9, 12e9, 41)
    fixtures = (
        TEM(),
        FreeSpace(0.7, "TE"),
        FreeSpace(0.7, "TM"),
        RectangularWaveguide.standard("WR-90"),
    )
    worst, count = 0.0, 0
    for fixture in fixtures:
        for _ in range(250):
            eps = complex(rng.uniform(-6, 10), -rng.uniform(0.05, 2))
            mu = complex(rng.uniform(-3, 4), -rng.uniform(0.05, 1))
            r = retrieve(Stack([Layer(1e-3, eps, mu)]).scattering(f, fixture), 1e-3, branch=0)
            worst = max(worst, float(np.max(np.abs(r.epsilon / eps - 1))))
            worst = max(worst, float(np.max(np.abs(r.mu / mu - 1))))
            count += 1
    return Check(
        f"{count} random 1 mm slabs, negative values included, in four fixtures",
        "relative error ≤ 1e-8",
        f"largest {worst:.0e}",
        worst <= 1e-8,
    )


def against_edgecem() -> Check:
    """Forward model against EdgeCEM's layer stack."""
    wall = [(2e-3, 3.4, 0.02), (9e-3, 1.1, 0.002), (30e-3, 6.0, 0.3), (1e-3, 1.0, 0.0)]
    there = LayerStack([WallLayer(*w) for w in wall])
    here = Stack([Layer(d, eps * (1 - 1j * tan)) for d, eps, tan in wall])
    f, worst = np.linspace(2e9, 18e9, 33), 0.0
    for theta in (0.0, 0.3, 0.9, 1.4):
        for pol in ("TE", "TM"):
            s = here.scattering(f, FreeSpace(theta, pol))
            for i, x in enumerate(f):
                other = there.response(x, np.array([np.cos(theta)]))
                worst = max(worst, abs(s.s11[i] - getattr(other, f"r_{pol.lower()}")[0]))
                worst = max(worst, abs(s.s21[i] - getattr(other, f"t_{pol.lower()}")[0]))
    return Check(
        "Forward model against EdgeCEM, four layers, 0 to 80°, TE and TM",
        "\\|ΔS\\| ≤ 1e-10",
        f"largest {worst:.0e}",
        worst <= 1e-10,
    )


def monte_carlo() -> Check:
    """Predicted standard deviations against 4,000 noisy copies."""
    rng = np.random.default_rng(3)
    f = np.linspace(9e9, 11e9, 5)
    clean = Stack([Layer(3e-3, 3 - 0.2j)]).scattering(f, TEM())
    noise, dd, dz = 0.004, 2e-5, 3e-5
    said = retrieve(clean, 3e-3, branch=0, noise=noise, thickness_std=dd, plane_std=dz)
    runs = []
    for _ in range(4000):
        moved = clean.shift_planes(*rng.normal(0, dz, 2))
        jitter = rng.normal(0, noise, (5, 2, 2)) + 1j * rng.normal(0, noise, (5, 2, 2))
        r = retrieve(
            SParameters(f, moved.s + jitter, TEM()),
            3e-3 + rng.normal(0, dd),
            branch=0,
            reflection_sign_verified=True,
        )
        runs.append(np.concatenate([r.epsilon, r.mu]))
    seen = np.array(runs)
    predicted = np.concatenate([said.epsilon_std, said.mu_std])
    ratio = np.concatenate(
        [predicted.real / seen.real.std(axis=0), predicted.imag / seen.imag.std(axis=0)]
    )
    worst = float(np.max(np.abs(ratio - 1)))
    return Check(
        "Uncertainty against 4,000 noisy copies of one slab",
        "within 10 %",
        f"within {worst:.1%}",
        worst <= 0.1,
    )


def random_branches() -> Check:
    """Choice of branch over random slabs."""
    per = SLABS // len(KINDS)
    jobs = [(seed, kind) for kind in KINDS for seed in range(per)]
    with ProcessPoolExecutor(6) as pool:
        got = Counter(pool.map(outcome, *zip(*jobs, strict=True), chunksize=50))
    answers = got["right"] + got["wrong"] + got["flagged"]
    return Check(
        f"Choice of branch over {len(jobs):,} random slabs in {len(KINDS)} kinds",
        "none (a rule, not a bar, is enforced: never one silent answer)",
        f"{got['right']:,} right, {got['ambiguous']:,} left open, {got['flagged']} chosen but "
        f"rejected by the verdict, {got['wrong']} wrong of {answers:,} answers",
        None,
    )


def ptfe() -> Iterator[Check]:
    """Measured PTFE in five bands."""
    for band in ("WR-284", "WR-187", "WR-137", "WR-90"):
        path = ROOT / "tests" / "data" / "ptfe" / f"{band.lower().replace('-', '')}.s2p"
        s = read_touchstone(path, RectangularWaveguide.standard(band))
        found = fit(s, 3e-3)
        eps = complex(found.epsilon.background)
        mu = float(np.nanmedian(retrieve(found.corrected(), 3e-3).mu.real))
        met = found.reflection_sign < 0 and 2.0 <= eps.real <= 2.1 and abs(mu - 1) <= 0.05
        yield Check(
            f"PTFE, {band}",
            "ε′ from 2.0 to 2.1, \\|μ′ − 1\\| ≤ 0.05, reversed sign found",
            f"ε′ {eps.real:.4f}, μ′ {mu:.3f}, sign {'' if found.reflection_sign < 0 else 'not '}"
            "found",
            met,
        )
    s = read_touchstone(
        ROOT / "tests" / "data" / "ptfe" / "wr62.s2p", RectangularWaveguide.standard("WR-62")
    )
    found = fit(s, 3e-3)
    yield Check(
        "PTFE, WR-62, a file no slab explains",
        "`INCONSISTENT_DATA`",
        f"`{found.verdict}`, rms misfit {found.rms:.2f}",
        found.verdict is Verdict.INCONSISTENT_DATA,
    )


def blind() -> Iterator[Check]:
    """Polypyrrole, run once."""
    data = json.loads((ROOT / "benchmarks" / "heldout.json").read_text(encoding="utf-8"))
    for name, met, tried in data["expectations"]:
        yield Check(f"Polypyrrole: {name}", f"all {tried}", f"{met} of {tried}", met == tried)


def adl() -> Iterator[Check]:
    """Artificial dielectric against radiantarray."""
    sys.path.insert(0, str(ROOT / "tests"))
    from radiantarray.adl import ArtificialDielectric

    from test_consumers import patch_slab

    f, period = np.linspace(1e9, 5e9, 81), 3e-3
    for gap, spacing in ((0.4e-3, 1.0e-3), (1.0e-3, 1.0e-3), (0.4e-3, 0.5e-3)):
        known = ArtificialDielectric(period, gap, spacing, 4, 1e-3).effective_permittivity
        thin, thick = (patch_slab(f, period, gap, spacing, n) for n in (4, 6))
        r = retrieve(thin, 4 * spacing, period=period, second=(thick, 6 * spacing))
        off = float(np.max(np.abs(r.epsilon / known - 1)))
        yield Check(
            f"Artificial dielectric, {1e3 * gap:g} mm gaps, {1e3 * spacing:g} mm between sheets",
            f"ε within 3 % of radiantarray's {known:.3f}",
            f"within {off:.1%}",
            off <= 0.03,
        )


def solver_slabs() -> Iterator[Check]:
    """Slabs solved by EdgeFEM."""
    for case in slabs():
        r = retrieve(case.sparams, case.thickness, branch=0)
        off = max(
            float(np.max(np.abs(r.epsilon / case.epsilon - 1))),
            float(np.max(np.abs(r.mu / case.mu - 1))),
        )
        eps, mu = (f"{v.real:g}{v.imag:+g}j" if v.imag else f"{v.real:g}" for v in case.values)
        yield Check(
            f"EdgeFEM slab, ε = {eps}, μ = {mu}, up to 10 GHz",
            "ε and μ within 2 %",
            f"within {off:.1%}",
            off <= 0.02,
        )


def loop() -> Iterator[Check]:
    """Loop and wire cell in two field solvers."""
    thesis = {"continuous": 6.3, "cut": 6.9}
    for wire, known in thesis.items():
        a, b = (dip(cell(solver, wire)) for solver in ("edgefem", "openems"))
        yield Check(
            f"Loop with {wire} wire: frequency of the dip in S21",
            "EdgeFEM and openEMS within 3 %",
            f"{a / 1e9:.2f} and {b / 1e9:.2f} GHz, {abs(a / b - 1):.1%} apart",
            abs(a / b - 1) <= 0.03,
        )
        yield Check(
            f"Loop with {wire} wire: against the thesis (HFSS, {known} GHz read from its text)",
            "none",
            f"EdgeFEM {a / 1e9 / known - 1:+.1%}, openEMS {b / 1e9 / known - 1:+.1%}",
            None,
        )


def page() -> str:
    """Run everything and return the page."""
    exact = [round_trip(), against_edgecem(), monte_carlo(), random_branches()]
    measured, held = list(ptfe()), list(blind())
    solved = [*solver_slabs(), *loop(), *adl()]
    every = [*exact, *measured, *held, *solved]
    judged = [c for c in every if c.met is not None]
    missed = [c.name for c in judged if not c.met]
    text = (ROOT / "benchmarks" / "validation.template.md").read_text(encoding="utf-8")
    for key, value in {
        "COUNT": f"{len(judged) - len(missed)} of {len(judged)}",
        "MISSED": "\n".join(f"- {name}" for name in missed) or "- none",
        "EXACT": table(exact),
        "PTFE": table(measured),
        "BLIND": table(held),
        "SOLVED": table(solved),
    }.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def verdicts(text: str) -> list[str]:
    """Every line without the results, whose last digits depend on the machine."""
    out = []
    for line in text.splitlines():
        cells = line.replace("\\|", "¦").split("|")
        out.append("|".join(cells[:3] + cells[4:]) if len(cells) == 6 else line)
    return out


def main() -> int:
    """Write the page, or compare it with the committed one."""
    text = page()
    if "--check" in sys.argv:
        old, new = verdicts(PAGE.read_text(encoding="utf-8")), verdicts(text)
        changes = [f"- {a}\n+ {b}" for a, b in zip_longest(old, new) if a != b]
        print("\n".join(changes) or "docs/validation.md agrees with this run")
        return 1 if changes else 0
    PAGE.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
