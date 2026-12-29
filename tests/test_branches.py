"""How often the choice of branch is right, over random slabs.

Each case has its own material, band, thickness and noise. ``benchmarks/branches.py`` runs the
same cases by the thousand.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from metaretrieval import (
    TEM,
    Dispersion,
    Layer,
    Lorentz,
    SplitRing,
    Stack,
    Verdict,
    retrieve,
)
from metaretrieval.branches import Evidence, pick, real_part

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from branches import KINDS, outcome


@pytest.mark.parametrize("kind", KINDS)
def test_random_slabs_get_the_right_branch_or_none(kind):
    count = Counter(outcome(seed, kind) for seed in range(60))
    assert count["wrong"] == 0
    assert count["right"] >= 60 * KINDS[kind].answered


@pytest.mark.parametrize("where", [6e9, 10e9])
def test_real_part_follows_from_the_loss(where):
    """Exact for a resonance whose loss lies inside the band."""
    f = np.linspace(2e9, 18e9, 1601)
    eps = Dispersion(1, (Lorentz(0.2, where, 3e8),))(f)
    np.testing.assert_allclose(real_part(f, -eps.imag), eps.real - 1, atol=0.03)


def test_pick():
    good = Evidence(off=0.0, error=0.02, nonmagnetic=1.0, noise=0.0, gain=False)
    bad = Evidence(off=1.0, error=0.02, nonmagnetic=2.0, noise=0.0, gain=False)
    unsure = Evidence(off=0.4, error=0.3, nonmagnetic=2.0, noise=0.0, gain=True)
    dielectric = Evidence(off=0.3, error=0.3, nonmagnetic=0.01, noise=0.0, gain=False)
    assert pick([bad, good, bad], 0.4) == 1
    assert pick([good, good], 0.4) is None, "two fit"
    assert pick([bad, bad], 0.4) is None, "none fits"
    assert pick([good, unsure], 0.4) is None, "gain alone does not rule a branch out"
    assert pick([good, bad], 0.1) is None, "the band is too narrow for the dispersion"
    assert pick([dielectric, bad], 0.4) == 0
    assert pick([dielectric, bad], 0.1) is None, "nor for a permeability of one"


def test_reference_planes_do_not_change_the_branch():
    """Planes 0.6 mm outside a resonant sample give gain on every branch."""
    f = np.linspace(8e9, 12e9, 81)
    mu = Dispersion(1, (SplitRing(0.2, 10e9, 3e8),))
    s = Stack([Layer(3e-3, 3 - 0.02j, mu)]).scattering(f, TEM()).shift_planes(-0.6e-3, -0.6e-3)
    result = retrieve(s, 3e-3)
    assert result.best.branch == 0
    assert Verdict.EFFECTIVE_SLAB_ONLY in result.verdicts
