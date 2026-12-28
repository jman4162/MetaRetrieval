"""The joint fit of material, reference planes, thickness and reflection sign."""

import numpy as np
import pytest

from metaretrieval import (
    TEM,
    Dispersion,
    Layer,
    Lorentz,
    RectangularWaveguide,
    SParameters,
    SplitRing,
    Stack,
    Verdict,
    fit,
    fit_dispersion,
    retrieve,
)

F = np.linspace(8.2e9, 12.4e9, 61)
GUIDE = RectangularWaveguide.standard("WR-90")


def measured(eps, mu=1, d=3e-3, planes=(0, 0), sign=1, noise=0.0, fixture=GUIDE):
    s = Stack([Layer(d, eps, mu)]).scattering(F, fixture).shift_planes(-planes[0], -planes[1])
    s = s.negate_reflection() if sign < 0 else s
    rng = np.random.default_rng(3)
    jitter = noise * (rng.normal(size=s.s.shape) + 1j * rng.normal(size=s.s.shape))
    return type(s)(F, s.s + jitter, fixture)


@pytest.mark.parametrize("sign", [1, -1])
def test_finds_material_planes_and_sign(sign):
    found = fit(measured(2.1 - 0.01j, planes=(4e-4, -2e-4), sign=sign), 3e-3)
    assert found.epsilon(F[0]) == pytest.approx(2.1 - 0.01j, rel=1e-6)
    assert found.planes == pytest.approx((4e-4, -2e-4), abs=1e-9)
    assert found.reflection_sign == sign
    assert ("REFLECTION_SIGN" in {f.code for f in found.findings}) == (sign < 0)
    assert found.rms < 1e-8
    assert found.rms_other_sign > 1e-3


def test_corrected_data_retrieve_cleanly_and_say_what_was_done():
    raw = measured(2.1 - 0.01j, planes=(4e-4, -2e-4), sign=-1)
    fixed = fit(raw, 3e-3).corrected()
    assert len(fixed.corrections) == 2
    result = retrieve(fixed, 3e-3)
    np.testing.assert_allclose(result.epsilon, 2.1 - 0.01j, rtol=1e-5)
    np.testing.assert_allclose(result.mu, 1, rtol=1e-5)
    assert raw.corrections == ()


def test_errors_match_repeated_measurements():
    rng = np.random.default_rng(5)
    clean = measured(2.5 - 0.05j)
    runs = []
    for _ in range(60):
        jitter = rng.normal(0, 0.005, clean.s.shape) + 1j * rng.normal(0, 0.005, clean.s.shape)
        found = fit(type(clean)(F, clean.s + jitter, GUIDE), 3e-3)
        runs.append([complex(found.epsilon.background).real, found.planes[0]])
    predicted = [found.std["epsilon_real"], found.std["plane1"]]
    np.testing.assert_allclose(predicted, np.std(runs, axis=0), rtol=0.35)


def test_magnetic_and_dispersive_materials():
    eps = Dispersion(3, (Lorentz(0.4, 10e9, 8e8),))
    mu = Dispersion(1, (SplitRing(0.2, 9.5e9, 6e8),))
    found = fit(
        measured(eps, mu, d=2e-3, fixture=TEM()),
        2e-3,
        epsilon_poles=("lorentz",),
        mu_poles=("split_ring",),
        planes=False,
    )
    assert found.rms < 1e-6
    np.testing.assert_allclose(found.epsilon(F), eps(F), rtol=1e-4)
    np.testing.assert_allclose(found.mu(F), mu(F), rtol=1e-4)


def test_data_that_no_slab_gives():
    s = measured(2.1 - 0.01j)
    twisted = s.s.copy()
    twisted[:, 1, 0] *= np.exp(1.2j)
    twisted[:, 0, 1] *= np.exp(1.2j)
    twisted[:, 0, 0] *= 0.5
    found = fit(type(s)(F, twisted, GUIDE), 3e-3)
    assert found.verdict is Verdict.INCONSISTENT_DATA


def test_thickness_can_be_fitted_with_a_prior():
    s = measured(6 - 0.05j, d=3.05e-3)
    found = fit(s, 3e-3, thickness_std=1e-4, planes=False)
    assert found.thickness == pytest.approx(3.05e-3, abs=2e-6)
    assert found.epsilon(F[0]) == pytest.approx(6 - 0.05j, rel=2e-3)


def test_too_few_points_are_underdetermined():
    s = measured(2.1 - 0.01j)
    with pytest.raises(ValueError, match="too few"):
        fit(s.select(every=60), 3e-3, epsilon_poles=("lorentz", "lorentz", "lorentz"))


def test_dispersion_fit_recovers_poles():
    f = np.linspace(6e9, 14e9, 101)
    truth = Dispersion(2.5, (Lorentz(0.6, 11e9, 5e8),))
    found = fit_dispersion(f, truth(f), ("lorentz",))
    assert found.rms < 1e-8
    assert found.model.poles[0].f0 == pytest.approx(11e9, rel=1e-6)
    with pytest.raises(ValueError, match="unknown poles"):
        fit_dispersion(f, truth(f), ("gauss",))


@pytest.mark.parametrize("seed", range(4))
def test_a_relaxation_the_data_lack_is_reported_not_overflowed(seed):
    rng = np.random.default_rng(seed)
    f = np.linspace(2.6e9, 3.95e9, 101)
    s = Stack([Layer(2e-3, 1.5)]).scattering(f, RectangularWaveguide.standard("WR-284"))
    noise = 0.002 * (rng.normal(size=s.s.shape) + 1j * rng.normal(size=s.s.shape))
    found = fit(SParameters(f, s.s + noise, s.fixture), 2e-3, epsilon_poles=("debye",))
    assert np.median(found.epsilon(f).real) == pytest.approx(1.5, abs=0.02)
    assert all(np.isfinite([pole.strength, pole.tau]).all() for pole in found.epsilon.poles)
