"""Curves from EdgeFEM and openEMS, stored in data/fullwave."""

import sys
from pathlib import Path

import numpy as np
import pytest

from metaretrieval import Verdict, retrieve

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from fullwave import cell, dip, slabs

CELL = 5.4e-3


@pytest.mark.parametrize("case", slabs(), ids=lambda c: f"{c.epsilon} {c.mu}")
def test_edgefem_slab_gives_back_its_material(case):
    result = retrieve(case.sparams, case.thickness, branch=0, reflection_sign_verified=True)
    np.testing.assert_allclose(result.epsilon, case.epsilon, rtol=0.02)
    np.testing.assert_allclose(result.mu, case.mu, rtol=0.02)
    # The solver takes a constant below one. No passive material has it, and the result says so.
    exists = min(np.real(case.epsilon), np.real(case.mu)) >= 1
    assert {x.code for x in result.findings} == (set() if exists else {"NOT_CAUSAL"})


@pytest.mark.parametrize("wire", ["continuous", "cut"])
def test_two_solvers_agree_on_the_loop(wire):
    a, b = (dip(cell(solver, wire)) for solver in ("edgefem", "openems"))
    assert a == pytest.approx(b, rel=0.03)


def test_one_cell_leaves_the_branch_open_and_the_first_branch_is_double_negative():
    result = retrieve(cell("openems", "continuous"), CELL, period=CELL)
    assert result.verdict is Verdict.AMBIGUOUS_BRANCH
    first = result.select(0)
    assert "ONE_THICKNESS" in {f.code for f in first.findings}
    f = first.frequency / 1e9
    both = f[(first.epsilon.real < 0) & (first.mu.real < 0)]
    assert both.min() == pytest.approx(6.3, abs=0.1)
    assert both.max() == pytest.approx(6.8, abs=0.1)


def test_two_cells_agree_with_one_away_from_the_resonance_only():
    one, two = (cell("openems", "continuous", n) for n in (1, 2))
    result = retrieve(one, CELL, period=CELL, second=(two, 2 * CELL), max_index=5)
    assert result.best.branch == 0
    assert result.verdict is Verdict.EFFECTIVE_SLAB_ONLY
    apart = next(f for f in result.findings if f.code == "THICKNESS_DEPENDENT")
    f = result.frequency / 1e9
    assert not np.any(np.array(apart.where)[f < 5.2])
    assert np.all(np.array(apart.where)[(f > 5.32) & (f < 7.33)])
    double = retrieve(two, 2 * CELL, period=CELL, max_index=2)
    low = (f >= 3) & (f <= 5)
    np.testing.assert_allclose(double.epsilon[low], result.epsilon[low], rtol=0.04)
    np.testing.assert_allclose(double.mu[low], result.mu[low], rtol=0.04)
    both = [(r.epsilon.real < 0) & (r.mu.real < 0) for r in (result, double)]
    assert f[both[0] & both[1]].min() == pytest.approx(6.3, abs=0.03)
    assert f[both[0] & both[1]].max() == pytest.approx(6.75, abs=0.03)
