"""Retrieval, branches, uncertainty and verdicts, against slabs whose material is known."""

import numpy as np
import pytest

from metaretrieval import (
    TEM,
    AmbiguousBranchError,
    Debye,
    Dispersion,
    Drude,
    FreeSpace,
    Layer,
    Lorentz,
    RectangularWaveguide,
    SParameters,
    SplitRing,
    Stack,
    Verdict,
    load_result,
    retrieve,
    retrieve_nonmagnetic,
)

F = np.linspace(8e9, 12e9, 81)
FIXTURES = [
    TEM(),
    FreeSpace(0.6, "TE"),
    FreeSpace(0.6, "TM"),
    RectangularWaveguide.standard("WR-90"),
]


def slab(eps, mu, d, fixture=None, f=F):
    return Stack([Layer(d, eps, mu)]).scattering(f, fixture or TEM())


def codes(result):
    return {finding.code for finding in result.findings}


@pytest.mark.parametrize("fixture", FIXTURES, ids=str)
@pytest.mark.parametrize(
    ("eps", "mu", "d"),
    [
        (4, 1, 2e-3),
        (4 - 0.4j, 1, 2e-3),
        (3 - 0.3j, 1.5 - 0.15j, 2e-3),
        (1.5, 4, 2e-3),
        (-2 - 0.1j, 1, 2e-3),
        (-2 - 0.1j, -1.5 - 0.1j, 1e-3),
    ],
)
def test_round_trip(fixture, eps, mu, d):
    result = retrieve(slab(eps, mu, d, fixture), d, branch=0)
    np.testing.assert_allclose(result.epsilon, eps, rtol=1e-8)
    np.testing.assert_allclose(result.mu, mu, rtol=1e-8)


@pytest.mark.parametrize("d", [2e-3, 11e-3, 26e-3, 61e-3])
@pytest.mark.parametrize("fixture", FIXTURES, ids=str)
def test_thick_slabs_get_the_right_branch_or_none(d, fixture):
    eps, mu = 4 - 0.05j, 1.2 - 0.01j
    s = slab(eps, mu, d, fixture)
    alone = retrieve(s, d)
    settled = retrieve(s, d, second=(slab(eps, mu, 2e-3, fixture), 2e-3))
    assert settled.chosen is not None
    if fixture == TEM() or d == 2e-3:
        assert alone.chosen is not None
    if alone.chosen is None:
        # Off normal incidence one thickness fits other passive materials as well.
        assert alone.verdict is Verdict.AMBIGUOUS_BRANCH
        assert settled.best.branch in [c.branch for c in alone.likeliest()]
    for result in (alone, settled):
        if result.chosen is not None:
            good = result.verdict_mask(Verdict.LOCAL_MODEL_SUPPORTED)
            assert good.mean() > 0.6
            np.testing.assert_allclose(result.epsilon[good], eps, rtol=1e-7)
            np.testing.assert_allclose(result.mu[good], mu, rtol=1e-7)


def test_noise_on_a_low_loss_slab_does_not_flip_the_wave():
    f = np.linspace(2e9, 18e9, 161)
    clean = slab(4 - 0.02j, 1, 8e-3, f=f)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        error = 3e-3 * (rng.normal(size=clean.s.shape) + 1j * rng.normal(size=clean.s.shape))
        s = SParameters(f, clean.s + error, clean.fixture)
        result = retrieve_nonmagnetic(s, 8e-3, noise=3e-3)
        assert codes(result) == set()
        assert np.all(result.index.real > 0)


def test_in_band_resonance_keeps_its_branch():
    eps = Dispersion(3, (Lorentz(0.4, 10e9, 6e8),))
    mu = Dispersion(1, (SplitRing(0.15, 9.5e9, 4e8),))
    f = np.linspace(6e9, 14e9, 401)
    for d in (1.5e-3, 9e-3):
        result = retrieve(slab(eps, mu, d, f=f), d)
        assert result.chosen is not None, d
        np.testing.assert_allclose(result.epsilon, eps(f), rtol=1e-6)
        np.testing.assert_allclose(result.mu, mu(f), rtol=1e-6)


def test_thin_double_negative_slab():
    both = Dispersion(1, (Drude(14e9, 1e8),))
    result = retrieve(slab(both, both, 1.3e-3), 1.3e-3)
    np.testing.assert_allclose(result.epsilon, both(F), rtol=1e-6)
    assert np.all(result.index.real[F < 9.5e9] < 0)


def test_thick_double_negative_slab_is_ambiguous_until_a_second_thickness_settles_it():
    both = Dispersion(1, (Drude(14.1e9, 1e8),))
    thick = slab(both, both, 10e-3)
    result = retrieve(thick, 10e-3)
    assert result.chosen is None
    assert result.verdict is Verdict.AMBIGUOUS_BRANCH
    assert len(result.candidates) >= 3
    with pytest.raises(AmbiguousBranchError, match="second thickness"):
        _ = result.epsilon
    settled = retrieve(thick, 10e-3, second=(slab(both, both, 7e-3), 7e-3))
    assert settled.chosen is not None
    np.testing.assert_allclose(settled.epsilon, both(F), rtol=1e-6)


def test_a_second_thickness_in_a_simple_ratio_cannot_settle_the_branch_and_says_so():
    f = np.linspace(9.6e9, 10.4e9, 41)
    first, double, other = (slab(4 - 0.1j, 1.3, d, f=f) for d in (20e-3, 40e-3, 27e-3))
    unclear = retrieve(first, 20e-3, second=(double, 40e-3), noise=5e-3)
    assert unclear.verdict is Verdict.AMBIGUOUS_BRANCH
    assert "branches fit both thicknesses" in unclear.branch_reason
    settled = retrieve(first, 20e-3, second=(other, 27e-3), noise=5e-3)
    np.testing.assert_allclose(settled.epsilon, 4 - 0.1j, rtol=1e-6)


def test_noise_on_a_narrow_band_is_ambiguous():
    f = np.linspace(9.99e9, 10.01e9, 21)
    s = slab(4 - 0.05j, 1, 40e-3, f=f)
    rng = np.random.default_rng(1)
    noise = 0.01 * (rng.normal(size=s.s.shape) + 1j * rng.normal(size=s.s.shape))
    noisy = type(s)(s.frequency, s.s + noise, s.fixture)
    assert retrieve(noisy, 40e-3, noise=0.01).chosen is None


def test_choosing_a_branch_is_recorded():
    s = slab(4, 1, 2e-3)
    result = retrieve(s, 2e-3, branch=1)
    assert result.candidates[result.chosen].branch == 1
    assert "caller" in result.branch_reason
    again = retrieve(s, 2e-3).select(1)
    np.testing.assert_allclose(again.epsilon, result.epsilon)
    with pytest.raises(ValueError, match="no branch 99"):
        retrieve(s, 2e-3).select(99)


@pytest.mark.parametrize("method", [retrieve, retrieve_nonmagnetic])
def test_a_branch_chosen_by_hand_passes_the_same_checks(method, tmp_path):
    f = np.linspace(9.6e9, 10.4e9, 41)
    s, other = (slab(4 - 0.1j, 1.3, d, f=f) for d in (40e-3, 25e-3))
    options = {"period": 5e-3, "noise": 5e-3, "second": (other, 24e-3)}
    asked = method(s, 40e-3, branch=0, **options)
    found = method(s, 40e-3, **options)
    path = found.save(tmp_path / "r.json")
    for result in (found, load_result(path)):
        picked = result.select(0)
        assert codes(picked) == codes(asked) != set()
        assert picked.verdicts == asked.verdicts
        assert picked.second[1] == 24e-3


def test_picking_a_branch_does_not_certify_a_structured_sample():
    f = np.linspace(9.6e9, 10.4e9, 41)
    s = slab(4 - 0.1j, 1.3, 40e-3, f=f)
    unclear = retrieve(s, 40e-3, period=2e-3, noise=5e-3)
    assert unclear.verdict is Verdict.AMBIGUOUS_BRANCH
    picked = unclear.select(0)
    assert "ONE_THICKNESS" in codes(picked)
    assert picked.verdict is not Verdict.LOCAL_MODEL_SUPPORTED


def test_half_wave_point_is_flagged_and_nonmagnetic_retrieval_survives_it():
    d, eps = 7.5e-3, 4 - 0.004j  # half a wavelength at 10 GHz
    s = slab(eps, 1, d)
    general = retrieve(s, d)
    at = np.argmin(np.abs(F - 10e9))
    assert general.verdicts[at] is Verdict.ILL_CONDITIONED
    assert general.verdicts[0] is not Verdict.ILL_CONDITIONED
    assert "HALF_WAVE" in codes(general)
    fixed = retrieve_nonmagnetic(s, d)
    assert fixed.verdict is Verdict.LOCAL_MODEL_SUPPORTED
    np.testing.assert_allclose(fixed.epsilon, eps, rtol=1e-8)
    np.testing.assert_array_equal(fixed.mu, 1)


@pytest.mark.parametrize("d", [2e-3, 9e-3, 30e-3])
@pytest.mark.parametrize("fixture", FIXTURES, ids=str)
def test_nonmagnetic_round_trip(d, fixture):
    result = retrieve_nonmagnetic(slab(2.1 - 0.02j, 1, d, fixture), d)
    np.testing.assert_allclose(result.epsilon, 2.1 - 0.02j, rtol=1e-8)


def test_nonmagnetic_retrieval_says_when_the_sample_is_magnetic():
    result = retrieve_nonmagnetic(slab(3, 2, 2e-3), 2e-3)
    assert result.verdict is Verdict.INCONSISTENT_DATA
    assert "NOT_NONMAGNETIC" in codes(result)


@pytest.mark.parametrize("fixture", [TEM(), RectangularWaveguide.standard("WR-90")], ids=str)
def test_reversed_reflection_sign_is_reported_not_applied(fixture):
    s = slab(2.07 - 0.005j, 1, 3e-3, fixture)
    wrong = s.negate_reflection()
    result = retrieve(wrong, 3e-3)
    assert "REFLECTION_SIGN" in codes(result)
    assert result.verdict is Verdict.UNDERDETERMINED
    assert not np.allclose(result.mu, 1, atol=0.3)
    fixed = retrieve(wrong.negate_reflection(), 3e-3)
    assert codes(fixed) == set()
    np.testing.assert_allclose(fixed.epsilon, 2.07 - 0.005j, rtol=1e-8)


def test_a_real_magnetic_material_passes_once_the_sign_is_vouched_for():
    s = slab(1, 3 - 0.1j, 2e-3)
    assert "REFLECTION_SIGN" in codes(retrieve(s, 2e-3))
    sure = retrieve(s, 2e-3, reflection_sign_verified=True)
    assert codes(sure) == set()
    assert sure.verdict is Verdict.LOCAL_MODEL_SUPPORTED


def test_bad_measurements_are_flagged():
    s = slab(3 - 0.1j, 1, 3e-3)
    gain, one_way, lopsided = s.s.copy(), s.s.copy(), s.s.copy()
    gain[:10] *= 1.2
    one_way[20:30, 0, 1] *= 0.8
    lopsided[40:50, 1, 1] *= np.exp(0.8j)
    for matrix, code, where in (
        (gain, "NOT_PASSIVE", slice(0, 10)),
        (one_way, "NOT_RECIPROCAL", slice(20, 30)),
        (lopsided, "NOT_SYMMETRIC", slice(40, 50)),
    ):
        result = retrieve(type(s)(F, matrix, TEM()), 3e-3)
        assert code in codes(result)
        assert set(result.verdicts[where]) == {Verdict.INCONSISTENT_DATA}
        assert result.verdicts[60] is Verdict.LOCAL_MODEL_SUPPORTED


def test_retrieved_gain_means_slab_only():
    """Reference planes left 0.6 mm outside a resonant sample give gain no material has."""
    mu = Dispersion(1, (Lorentz(0.2, 10e9, 3e8),))
    s = slab(3 - 0.02j, mu, 3e-3)
    assert codes(retrieve(s, 3e-3)) == set()
    result = retrieve(s.shift_planes(-0.6e-3, -0.6e-3), 3e-3)
    assert codes(result) == {"GAIN"}
    assert Verdict.EFFECTIVE_SLAB_ONLY in set(result.verdicts)


@pytest.mark.parametrize("fixture", [TEM(), RectangularWaveguide.standard("WR-90")], ids=str)
@pytest.mark.parametrize("factor", [1.5, 2, 1000])
def test_a_thickness_entered_too_large_is_noticed(fixture, factor):
    s = slab(4 - 0.1j, 1, 2e-3, fixture)
    assert codes(retrieve(s, 2e-3)) == set()
    result = retrieve(s, factor * 2e-3, branch=0)
    assert result.verdict is Verdict.EFFECTIVE_SLAB_ONLY
    found = next(f for f in result.findings if f.code == "NOT_CAUSAL")
    assert ("at most about 2 mm" in found.message) == (fixture == TEM())


def test_the_other_time_convention_is_named():
    s = slab(4 - 0.1j, 1, 2e-3)
    result = retrieve(s.conjugate(), 2e-3)
    found = next(f for f in result.findings if f.code == "NOT_CAUSAL")
    assert "conjugate()" in found.message
    assert codes(retrieve(s.conjugate().conjugate(), 2e-3)) == set()


@pytest.mark.parametrize(
    "eps",
    [
        Dispersion(1.0, (Drude(20e9, 1e8),)),
        Dispersion(1.5, (Drude(12e9, 3e9),)),
        Dispersion(1.0, (Lorentz(0.8, 7e9, 2e8),)),
        Dispersion(1.0, (Lorentz(0.8, 10e9, 5e8),)),
        Dispersion(1.0, (Debye(3.0, 1.2e-11),)),
        Dispersion(1.0),
    ],
)
def test_passive_values_below_one_that_rise_are_accepted(eps):
    result = retrieve(slab(eps, 1, 2e-3), 2e-3, branch=0, noise=1e-3)
    assert "NOT_CAUSAL" not in codes(result)


def test_a_permeability_below_one_is_accepted_for_a_structure_only():
    s = slab(6 - 0.01j, 0.6, 2e-3)
    assert "NOT_CAUSAL" in codes(retrieve(s, 2e-3))
    assert "NOT_CAUSAL" not in codes(retrieve(s, 2e-3, period=1e-3))


def test_the_second_thickness_may_have_its_own_frequencies():
    first = slab(9 - 0.1j, 1.3, 8e-3)
    f = np.linspace(8.5e9, 11e9, 57)
    other = slab(9 - 0.1j, 1.3, 5e-3, f=f)
    result = retrieve(first, 8e-3, second=(other, 5e-3))
    np.testing.assert_allclose(result.epsilon, 9 - 0.1j, rtol=1e-6)
    assert "THICKNESS_DEPENDENT" not in codes(result)
    elsewhere = slab(9 - 0.1j, 1.3, 5e-3, f=f / 4)
    with pytest.raises(ValueError, match="shares no frequency"):
        retrieve(first, 8e-3, second=(elsewhere, 5e-3))


def test_cell_size_and_second_thickness_decide_locality():
    eps, d = 4 - 0.01j, 2e-3
    s = slab(eps, 1.5, d)
    assert retrieve(s, d).verdict is Verdict.LOCAL_MODEL_SUPPORTED
    cell = retrieve(s, d, period=d)
    assert cell.verdict is Verdict.EFFECTIVE_SLAB_ONLY
    assert "ONE_THICKNESS" in codes(cell)
    both = retrieve(s, d, period=d, second=(slab(eps, 1.5, 2 * d), 2 * d))
    assert both.verdict is Verdict.LOCAL_MODEL_SUPPORTED
    differs = retrieve(s, d, period=d, second=(slab(5, 1.5, 2 * d), 2 * d))
    assert differs.verdict is not Verdict.LOCAL_MODEL_SUPPORTED
    big = retrieve(s, d, period=12e-3)
    assert Verdict.MULTIMODE_OR_NONLOCAL in set(big.verdicts)


def test_no_sample_and_no_signal():
    air = retrieve(slab(1, 1, 2e-3), 2e-3)
    np.testing.assert_allclose(air.epsilon, 1, atol=1e-12)
    np.testing.assert_allclose(air.mu, 1, atol=1e-12)
    wall = retrieve(slab(4 - 4j, 1, 1.0), 1.0)
    assert set(wall.verdicts) == {Verdict.INSUFFICIENT_DATA}


@pytest.mark.parametrize("method", [retrieve, retrieve_nonmagnetic])
def test_uncertainty_matches_monte_carlo(method):
    rng = np.random.default_rng(7)
    f = np.linspace(9e9, 11e9, 5)
    eps, d, noise = 3 - 0.2j, 3e-3, 0.004
    clean = slab(eps, 1, d, f=f)
    options = {"branch": 0, "noise": noise, "thickness_std": 2e-5, "plane_std": 3e-5}
    predicted = method(clean, d, **options)
    runs = []
    for _ in range(800):
        moved = clean.shift_planes(*rng.normal(0, 3e-5, 2))
        jitter = rng.normal(0, noise, (5, 2, 2)) + 1j * rng.normal(0, noise, (5, 2, 2))
        noisy = type(clean)(f, moved.s + jitter, TEM())
        result = method(noisy, d + rng.normal(0, 2e-5), branch=0)
        runs.append((result.epsilon, result.mu))
    eps_runs, mu_runs = np.array(runs).transpose(1, 0, 2)
    np.testing.assert_allclose(predicted.epsilon_std.real, eps_runs.real.std(axis=0), rtol=0.1)
    np.testing.assert_allclose(predicted.epsilon_std.imag, eps_runs.imag.std(axis=0), rtol=0.1)
    np.testing.assert_allclose(predicted.mu_std.real, mu_runs.real.std(axis=0), rtol=0.1)
    np.testing.assert_allclose(predicted.mu_std.imag, mu_runs.imag.std(axis=0), rtol=0.1)


@pytest.mark.parametrize("bad", [0, -1, np.inf])
def test_refuses_bad_thickness(bad):
    with pytest.raises(ValueError, match="thickness"):
        retrieve(slab(4, 1, 2e-3), bad)


def test_refit_reproduces_the_data():
    s = slab(3 - 0.1j, 1.2, 3e-3, FreeSpace(0.5, "TM"))
    np.testing.assert_allclose(retrieve(s, 3e-3).refit().s, s.s, atol=1e-10)
