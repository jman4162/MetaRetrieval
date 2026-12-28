"""Exports carry plain dielectrics and refuse the rest. No other package is needed here."""

from types import SimpleNamespace

import numpy as np
import pytest

from metaretrieval import (
    TEM,
    Dispersion,
    Drude,
    Layer,
    Lorentz,
    SParameters,
    SplitRing,
    Stack,
    Verdict,
    retrieve,
)
from metaretrieval.interop import DielectricLayer, ExportRefused, as_dielectric, edgefem

F = np.linspace(8e9, 12e9, 81)


def result(eps, mu=1.0, d=2e-3, f=F, noise=0.0, **options):
    s = Stack([Layer(d, eps, mu)]).scattering(f, TEM())
    rng = np.random.default_rng(3)
    error = noise * (rng.normal(size=s.s.shape) + 1j * rng.normal(size=s.s.shape))
    s = SParameters(f, s.s + error, s.fixture, source="slab.s2p")
    return retrieve(s, d, noise=noise, **options)


def test_a_dielectric_goes_through():
    layer = as_dielectric(result(3.5 - 0.07j, noise=1e-3))
    assert layer.eps_r == pytest.approx(3.5, rel=2e-3)
    assert layer.loss_tangent == pytest.approx(0.02, abs=1e-3)
    assert (layer.thickness, layer.band, layer.forced) == (2e-3, (8e9, 12e9), ())
    assert "slab.s2p" in layer.label


@pytest.mark.parametrize(
    ("problem", "sample"),
    [
        ("mu", {"eps": 4, "mu": 1.5}),
        ("dispersion", {"eps": Dispersion(3, (Lorentz(0.5, 13e9, 5e8),))}),
        ("dispersion", {"eps": Dispersion(3 - 0.01j, (Drude(5e9, 1e9),))}),
        ("anisotropy", {"eps": 4, "period": 1e-4}),
        ("verdict", {"eps": 4, "period": 1.9e-3}),
        ("uncertain", {"eps": 2, "d": 1e-3, "noise": 0.02}),
    ],
)
def test_what_a_layer_cannot_hold_is_refused_unless_forced(problem, sample):
    r = result(**sample)
    if problem == "mu":
        r = r.select(0)
    with pytest.raises(ExportRefused, match="not a plain dielectric") as caught:
        as_dielectric(r)
    problems = caught.value.problems
    assert problem in problems
    layer = as_dielectric(r, force=tuple(problems))
    assert len(layer.forced) == len(problems)
    assert any(text.startswith(f"{problem}: ") for text in layer.forced)
    assert "FORCED" in layer.label
    others = tuple(set(problems) - {problem})
    with pytest.raises(ExportRefused):
        as_dielectric(r, force=others)


def test_a_narrower_band_can_avoid_the_problem():
    r = result(Dispersion(3, (Lorentz(0.5, 13e9, 5e8),)))
    layer = as_dielectric(r, band=(8e9, 8.2e9))
    assert layer.eps_r == pytest.approx(r.epsilon.real[2], rel=0.01)
    with pytest.raises(ValueError, match="no data between"):
        as_dielectric(r, band=(1e9, 2e9))


@pytest.mark.parametrize("eps", [0.5 - 0.01j, -3 - 0.1j])
def test_permittivity_below_one_cannot_be_forced(eps):
    r = result(eps)
    r = r.select(0)
    with pytest.raises(ExportRefused, match="cannot be forced") as caught:
        as_dielectric(r, force=("verdict", "mu", "dispersion"))
    assert "eps" in caught.value.problems


def test_an_ambiguous_branch_cannot_be_forced():
    f = np.linspace(9.6e9, 10.4e9, 41)
    r = result(4 - 0.1j, mu=1.3, d=40e-3, f=f, noise=5e-3)
    assert r.chosen is None
    with pytest.raises(ExportRefused, match=r"select\(\)"):
        as_dielectric(r, force=("verdict",))
    params = SimpleNamespace(omega=2 * np.pi * 10e9)
    with pytest.raises(ExportRefused, match=r"select\(\)"):
        edgefem.set_region(params, 1, r, force=("verdict",))


def test_unknown_force_is_an_error():
    with pytest.raises(ValueError, match="cannot force"):
        as_dielectric(result(4), force=("everything",))


def test_the_file_keeps_the_origin(tmp_path):
    layer = as_dielectric(result(4, 1.5).select(0), force=("mu", "verdict"))
    again = DielectricLayer.load(layer.save(tmp_path / "layer.json"))
    assert again == layer
    (tmp_path / "other.json").write_text('{"schema": "x"}')
    with pytest.raises(ValueError, match="does not follow"):
        DielectricLayer.load(tmp_path / "other.json")


class Params:
    """Stands in for pyedgefem.MaxwellParams."""

    def __init__(self, frequency):
        self.omega = 2 * np.pi * frequency
        self.eps, self.mu = {}, {}

    def set_eps_r_region(self, tag, value):
        self.eps[tag] = value

    def set_mu_r_region(self, tag, value):
        self.mu[tag] = value


def test_edgefem_region_takes_magnetic_and_dispersive_materials():
    eps, mu = Dispersion(4 - 0.05j), Dispersion(1, (SplitRing(0.2, 14e9, 5e8),))
    r = result(eps, mu)
    for f in (8e9, 10.012e9, 12e9):
        p = Params(f)
        edgefem.set_region(p, 7, r)
        assert p.eps[7] == pytest.approx(eps(np.array([f]))[0], rel=1e-3)
        assert p.mu[7] == pytest.approx(mu(np.array([f]))[0], rel=1e-3)
        q = Params(f)
        edgefem.set_region(q, 7, (eps, mu))
        assert q.mu[7] == mu(np.array([f]))[0]
        assert q.mu[7].imag < 0


def test_edgefem_region_refuses_other_frequencies_and_verdicts():
    r = result(4 - 0.05j)
    with pytest.raises(ExportRefused, match="outside the data"):
        edgefem.set_region(Params(13e9), 7, r)
    cell = result(4 - 0.05j, period=1.9e-3)
    assert Verdict.LOCAL_MODEL_SUPPORTED not in cell.verdicts
    with pytest.raises(ExportRefused, match="verdict"):
        edgefem.set_region(Params(10e9), 7, cell)
    p = Params(10e9)
    edgefem.set_region(p, 7, cell, force=("verdict",))
    assert p.eps[7] == pytest.approx(4 - 0.05j, rel=1e-6)


def test_a_sweep_from_edgefem_is_moved_to_the_sample():
    slab = Stack([Layer(2e-3, 4 - 0.05j, 1.5)]).scattering(F, TEM())
    boxed = slab.shift_planes(-5e-3, -7e-3)
    s = edgefem.from_sweep(F, list(boxed.s), air=(5e-3, 7e-3))
    np.testing.assert_allclose(s.s, slab.s, atol=1e-12)
    assert s.source == "EdgeFEM"
    assert len(s.corrections) == 1
