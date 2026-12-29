"""Against EdgeCEM and radiantarray, which were written independently."""

import numpy as np
import pytest

from metaretrieval import TEM, FreeSpace, Layer, SParameters, Stack, Verdict, retrieve
from metaretrieval.conventions import wavenumber
from metaretrieval.interop import as_dielectric

pytestmark = pytest.mark.consumers

F = np.linspace(2e9, 18e9, 9)
WALL = [(2e-3, 3.4, 0.02), (9e-3, 1.1, 0.002), (30e-3, 6.0, 0.3), (1e-3, 1.0, 0.0)]


@pytest.mark.parametrize("theta", [0.0, 0.3, 0.9, 1.4])
@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_forward_model_matches_edgecem(theta, pol):
    layers = pytest.importorskip("edgecem.layers")
    wall = layers.LayerStack([layers.Layer(*w) for w in WALL])
    ours = Stack([Layer(d, eps * (1 - 1j * tan)) for d, eps, tan in WALL])
    s = ours.scattering(F, FreeSpace(theta, pol))
    for i, f in enumerate(F):
        there = wall.response(f, np.array([np.cos(theta)]))
        r, t = (getattr(there, f"{x}_{pol.lower()}")[0] for x in "rt")
        assert abs(s.s11[i] - r) < 1e-10
        # EdgeCEM's t takes the field from face to face; so does S21.
        assert abs(s.s21[i] - t) < 1e-10
        back = wall.reversed.response(f, np.array([np.cos(theta)]))
        assert abs(s.s22[i] - getattr(back, f"r_{pol.lower()}")[0]) < 1e-10


def test_exported_layer_gives_the_measured_response_at_other_angles():
    layers = pytest.importorskip("edgecem.layers")
    from metaretrieval.interop import edgecem

    eps, d = 3.4 - 0.05j, 3e-3
    f = np.linspace(8e9, 12e9, 81)
    layer = edgecem.layer(retrieve(Stack([Layer(d, eps)]).scattering(f, TEM()), d))
    assert layer.name.startswith("MetaRetrieval, 8 to 12 GHz")
    wall = layers.LayerStack([layer])
    for pol in ("TE", "TM"):
        exact = Stack([Layer(d, eps)]).scattering(f, FreeSpace(0.8, pol))
        for i in (0, 40, 80):
            there = wall.response(f[i], np.array([np.cos(0.8)]))
            assert getattr(there, f"t_{pol.lower()}")[0] == pytest.approx(exact.s21[i], abs=1e-6)


def test_radiantarray_layer_keeps_its_origin_or_is_refused():
    pytest.importorskip("radiantarray")
    from metaretrieval.interop import radiantarray

    f = np.linspace(8e9, 12e9, 81)
    good = retrieve(Stack([Layer(2e-3, 3.4 - 0.05j)]).scattering(f, TEM()), 2e-3)
    layer = radiantarray.layer(good)
    assert layer.permittivity == pytest.approx(3.4 - 0.05j)
    magnetic = retrieve(Stack([Layer(2e-3, 3.4, 1.5)]).scattering(f, TEM()), 2e-3)
    with pytest.raises(ValueError, match="cannot record"):
        radiantarray.layer(magnetic, force=("mu", "verdict"))
    kept = as_dielectric(magnetic, force=("mu", "verdict"))
    assert radiantarray.layer(kept).eps_r == pytest.approx(3.4)


def patch_slab(f, period, gap, spacing, count):
    """S-parameters of patch sheets half a spacing inside the faces, from sheet admittances."""
    from radiantarray.constants import ETA0
    from radiantarray.stack import PatchSheet

    sheet = PatchSheet(period, gap, 1.0, 1.0, spacing, spacing)
    k = wavenumber(f)
    s = np.empty((f.size, 2, 2), complex)
    for i, k0 in enumerate(k):
        c, j = np.cos(k0 * spacing / 2), 1j * np.sin(k0 * spacing / 2)
        half = np.array([[c, j], [j, c]])
        y = sheet.admittance(k0, np.zeros(1), "TM")[0] * ETA0
        cell = half @ np.array([[1, 0], [y, 1]]) @ half
        (a, b), (c, d) = np.linalg.matrix_power(cell, count)
        total = a + b + c + d
        s[i] = np.array([[a + b - c - d, 2], [2, -a + b - c + d]]) / total
    return SParameters(f, s, TEM())


@pytest.mark.parametrize(("gap", "spacing"), [(0.4e-3, 1.0e-3), (1.0e-3, 1.0e-3), (0.4e-3, 0.5e-3)])
def test_artificial_dielectric_matches_radiantarray(gap, spacing):
    adl = pytest.importorskip("radiantarray.adl")
    period = 3e-3
    known = adl.ArtificialDielectric(period, gap, spacing, 4, 1e-3).effective_permittivity
    f = np.linspace(1e9, 5e9, 81)
    thin, thick = (patch_slab(f, period, gap, spacing, n) for n in (4, 6))
    result = retrieve(thin, 4 * spacing, period=period, second=(thick, 6 * spacing))
    assert result.verdict is Verdict.LOCAL_MODEL_SUPPORTED
    assert known > 1.5
    np.testing.assert_allclose(result.epsilon, known, rtol=0.03)
    np.testing.assert_allclose(result.mu, 1, atol=0.03)
