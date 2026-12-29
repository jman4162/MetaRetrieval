"""Conventions, fixtures, materials and the layered forward model."""

import numpy as np
import pytest

from metaretrieval import (
    TEM,
    Debye,
    Dispersion,
    Drude,
    FreeSpace,
    Layer,
    Lorentz,
    RectangularWaveguide,
    SplitRing,
    Stack,
)
from metaretrieval.conventions import C0, decaying, from_physics_convention

F = np.linspace(8e9, 12e9, 41)
FIXTURES = [
    TEM(),
    FreeSpace(0.6, "TE"),
    FreeSpace(0.6, "TM"),
    RectangularWaveguide.standard("WR-90"),
]


def test_decaying_root_never_grows():
    z = np.array([4, 4 - 1j, 4 + 1j, -4, -4 - 1e-9j, -4 + 1e-9j, 1j, -1j], complex)
    g = decaying(z)
    np.testing.assert_allclose(g**2, z)
    assert np.all(g.real >= 0)
    assert decaying(np.array([-4.0 + 0j]))[0] == 2j  # a lossless wave travels forward


def test_physics_convention_turns_gain_sign_into_loss():
    assert from_physics_convention(np.array([2 + 0.1j]))[0] == 2 - 0.1j


def test_waveguide_cutoff_and_unknown_name():
    guide = RectangularWaveguide.standard("WR-90")
    assert guide.cutoff == pytest.approx(6.557e9, rel=1e-3)
    assert RectangularWaveguide.standard("wr90") == guide
    with pytest.raises(ValueError, match="WR-91"):
        RectangularWaveguide.standard("WR-91")


@pytest.mark.parametrize("fixture", FIXTURES, ids=str)
def test_slab_matches_airy_formula(fixture):
    eps, mu, d = 3 - 0.2j, 1.5 - 0.1j, 4e-3
    k0 = 2 * np.pi * F / C0
    kt = fixture.transverse_wavenumber(F)
    g0, g = 1j * np.sqrt(k0**2 - kt**2), np.sqrt(kt**2 - eps * mu * k0**2 + 0j)
    z = g / (eps * g0) if fixture.polarization == "TM" else mu * g0 / g
    r, p = (z - 1) / (z + 1), np.exp(-g * d)
    s = Stack([Layer(d, eps, mu)]).scattering(F, fixture)
    np.testing.assert_allclose(s.s11, r * (1 - p**2) / (1 - r**2 * p**2), rtol=1e-12)
    np.testing.assert_allclose(s.s21, p * (1 - r**2) / (1 - r**2 * p**2), rtol=1e-12)
    np.testing.assert_allclose(s.s12, s.s21, rtol=1e-12)
    np.testing.assert_allclose(s.s22, s.s11, rtol=1e-12)


def test_splitting_a_layer_changes_nothing():
    whole = Stack([Layer(5e-3, 4 - 0.1j, 1.2), Layer(2e-3, 2)]).scattering(F, FreeSpace(0.5, "TM"))
    split = Stack([Layer(1e-3, 4 - 0.1j, 1.2), Layer(4e-3, 4 - 0.1j, 1.2), Layer(2e-3, 2)])
    np.testing.assert_allclose(split.scattering(F, FreeSpace(0.5, "TM")).s, whole.s, atol=1e-13)


def test_lossless_stack_conserves_power_and_lossy_one_does_not_create_it():
    s = Stack([Layer(5e-3, 4), Layer(3e-3, 1, 3)]).scattering(F, TEM())
    np.testing.assert_allclose(np.abs(s.s11) ** 2 + np.abs(s.s21) ** 2, 1, atol=1e-13)
    s = Stack([Layer(5e-3, 4 - 1j), Layer(3e-3, 1, 3 - 1j)]).scattering(F, TEM())
    assert np.all(np.abs(s.s11) ** 2 + np.abs(s.s21) ** 2 < 1)


def test_thick_lossy_wall_does_not_overflow():
    s = Stack([Layer(10.0, 4 - 4j), Layer(1e-3, 2)]).scattering(F, TEM())
    assert np.all(np.isfinite(s.s))
    np.testing.assert_allclose(s.s21, 0, atol=1e-200)


@pytest.mark.parametrize("eps_mu", [(-2, 1), (1, -2), (-2 - 0.1j, -1.5 - 0.1j), (-1, -1)])
def test_negative_materials_stay_passive(eps_mu):
    s = Stack([Layer(3e-3, *eps_mu)]).scattering(F, TEM())
    assert np.all(np.abs(s.s11) ** 2 + np.abs(s.s21) ** 2 <= 1 + 1e-12)


@pytest.mark.parametrize(
    "pole", [Debye(3, 1e-11), Drude(9e9, 1e8), Lorentz(1.2, 10e9, 5e8), SplitRing(0.3, 10e9, 5e8)]
)
def test_every_pole_absorbs(pole):
    f = np.geomspace(1e8, 1e11, 400)
    assert np.all(Dispersion(1, (pole,))(f).imag < 0)


def test_known_limits_of_the_poles():
    assert Dispersion(2, (Debye(3, 1e-11),))(1.0).real == pytest.approx(5)
    assert Dispersion(1, (Drude(10e9, 0),))(10e9) == pytest.approx(0)
    assert Dispersion(2, (Lorentz(1.2, 10e9, 1e6),))(1.0).real == pytest.approx(3.2)
    assert Dispersion(1, (SplitRing(0.3, 10e9, 1e6),))(1e13).real == pytest.approx(0.7, abs=1e-5)


def test_layers_accept_dispersion():
    eps = Dispersion(2, (Lorentz(0.5, 10e9, 1e9),))
    once = Stack([Layer(3e-3, eps)]).scattering(F, TEM())
    for i in (0, 20, 40):
        one = Stack([Layer(3e-3, complex(eps(F[i])))]).scattering(F[i : i + 1], TEM())
        np.testing.assert_allclose(one.s[0], once.s[i])


@pytest.mark.parametrize("bad", [0, -1e-3, np.nan])
def test_layer_refuses_bad_thickness(bad):
    with pytest.raises(ValueError, match="thickness"):
        Layer(bad, 2)


def test_layer_refuses_gain():
    with pytest.raises(ValueError, match="Im"):
        Stack([Layer(1e-3, 2 + 0.1j)]).scattering(F, TEM())
