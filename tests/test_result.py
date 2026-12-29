"""Saving, loading and describing results."""

import json

import numpy as np
import pytest

from metaretrieval import TEM, Layer, RectangularWaveguide, Stack, load_result, retrieve

F = np.linspace(8e9, 12e9, 41)


@pytest.fixture
def result():
    s = Stack([Layer(3e-3, 3 - 0.1j, 1.2)]).scattering(F, RectangularWaveguide.standard("WR-90"))
    return retrieve(s, 3e-3, noise=0.002, thickness_std=1e-5)


def test_round_trip_through_json(tmp_path, result):
    back = load_result(result.save(tmp_path / "r.json"))
    for name in ("epsilon", "mu", "index", "impedance", "epsilon_std", "mu_std", "frequency"):
        np.testing.assert_array_equal(getattr(back, name), getattr(result, name))
    np.testing.assert_array_equal(back.sparams.s, result.sparams.s)
    assert back.to_dict() == result.to_dict()


def test_json_is_strict_and_says_which_convention(tmp_path, result):
    text = result.save(tmp_path / "r.json").read_text()
    data = json.loads(text, parse_constant=lambda name: pytest.fail(f"{name} is not JSON"))
    assert data["convention"] == "exp(+jwt)"
    assert data["chosen_branch"] == 0
    assert set(data["candidates"][0]) >= {"epsilon", "mu", "turns_off", "misfit"}


def test_flagged_and_missing_points_survive(tmp_path):
    s = Stack([Layer(7.5e-3, 4)]).scattering(F, TEM())
    broken = s.s.copy()
    broken[5] = np.nan
    result = retrieve(type(s)(F, broken, TEM()), 7.5e-3)
    back = load_result(result.save(tmp_path / "r.json"))
    assert back.verdicts == result.verdicts
    assert np.isnan(back.epsilon[5])


def test_refuses_other_files(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"schema": "something/2"}')
    with pytest.raises(ValueError, match="something/2"):
        load_result(path)


def test_every_verdict_has_a_sentence():
    from metaretrieval import Verdict

    assert all(v.meaning.endswith(".") for v in Verdict)
