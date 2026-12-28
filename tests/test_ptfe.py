"""Measured PTFE in five waveguide bands. See data/ptfe/README.md for the source."""

from pathlib import Path

import numpy as np
import pytest

from metaretrieval import RectangularWaveguide, Verdict, fit, read_touchstone, retrieve

DATA = Path(__file__).parent / "data" / "ptfe"
D = 3e-3
# Fitted permittivity. PTFE is 2.0 to 2.1; WR-90 lies 0.0005 below that.
EPSILON = {"WR-284": 2.073, "WR-187": 2.059, "WR-137": 2.001, "WR-90": 1.9995}


def load(band):
    path = DATA / f"{band.lower().replace('-', '')}.s2p"
    return read_touchstone(path, RectangularWaveguide.standard(band))


@pytest.mark.parametrize("band", EPSILON)
def test_as_recorded_the_sign_is_questioned(band):
    result = retrieve(load(band), D)
    assert "REFLECTION_SIGN" in {f.code for f in result.findings}
    assert result.verdict in (Verdict.UNDERDETERMINED, Verdict.INCONSISTENT_DATA)
    assert np.nanmedian(result.epsilon.real) < 1, "nothing is corrected silently"


@pytest.mark.parametrize("band", EPSILON)
def test_the_fit_finds_the_sign_and_the_permittivity(band):
    fitted = fit(load(band), D)
    assert fitted.reflection_sign == -1
    assert fitted.epsilon.background.real == pytest.approx(EPSILON[band], abs=2e-3)
    assert max(map(abs, fitted.planes)) < 0.2e-3
    general = retrieve(fitted.corrected(), D)
    assert np.nanmedian(general.mu.real) == pytest.approx(1, abs=0.05)
    assert np.nanmedian(general.epsilon.real) == pytest.approx(EPSILON[band], abs=0.02)


def test_the_wr62_data_are_called_inconsistent():
    s = load("WR-62")
    assert retrieve(s, D).verdict is Verdict.INCONSISTENT_DATA
    fitted = fit(s, D)
    assert fitted.verdict is Verdict.INCONSISTENT_DATA
    assert fitted.rms > 0.1
