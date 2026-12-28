"""The S-parameter container, its corrections and Touchstone files."""

import numpy as np
import pytest

from metaretrieval import (
    TEM,
    Layer,
    RectangularWaveguide,
    SParameters,
    Stack,
    read_touchstone,
    write_touchstone,
)

F = np.linspace(8.2e9, 12.4e9, 22)
GUIDE = RectangularWaveguide.standard("WR-90")


@pytest.fixture
def slab():
    return Stack([Layer(3e-3, 2.1 - 0.01j)]).scattering(F, GUIDE)


def test_shift_planes_equals_removing_air(slab):
    padded = Stack([Layer(4e-3, 1), Layer(3e-3, 2.1 - 0.01j), Layer(7e-3, 1)])
    moved = padded.scattering(F, GUIDE).shift_planes(4e-3, 7e-3)
    np.testing.assert_allclose(moved.s, slab.s, atol=1e-12)
    assert "4" in moved.corrections[0]
    assert "7" in moved.corrections[0]


def test_corrections_undo_themselves_and_are_recorded(slab):
    twice = slab.negate_reflection().negate_reflection()
    np.testing.assert_array_equal(twice.s, slab.s)
    assert len(twice.corrections) == 2
    np.testing.assert_array_equal(slab.conjugate().s, slab.s.conj())
    assert slab.corrections == ()


def test_select_and_thin(slab):
    part = slab.select(9e9, 11e9, every=2)
    assert part.frequency.min() >= 9e9
    assert part.frequency.max() <= 11e9
    assert np.all(np.isin(part.frequency, slab.frequency))
    with pytest.raises(ValueError, match="no points"):
        slab.select(1e9, 2e9)


@pytest.mark.parametrize("form", ["RI", "MA", "DB"])
def test_touchstone_round_trip(tmp_path, slab, form):
    path = write_touchstone(tmp_path / "slab.s2p", slab, form=form)
    back = read_touchstone(path, GUIDE)
    np.testing.assert_allclose(back.s, slab.s, atol=1e-12)
    np.testing.assert_allclose(back.frequency, slab.frequency)
    assert back.source == "slab.s2p"


def test_touchstone_column_order_and_units(tmp_path):
    path = tmp_path / "x.s2p"
    path.write_text("! note\n# GHz S RI R 50\n1 11 0 21 0 12 0 22 0 ! tail\n2 1 1 2 2 3 3 4 4\n")
    s = read_touchstone(path, TEM())
    np.testing.assert_array_equal(s.frequency, [1e9, 2e9])
    np.testing.assert_array_equal(s.s[0], [[11, 12], [21, 22]])


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("# GHz Y RI R 50\n1 1 0 1 0 1 0 1 0\n", "S-parameters"),
        ("# GHz S RI R 50\n1 1 0 1 0\n", "9 numbers"),
        ("[Version] 2.0\n# GHz S RI R 50\n", "version 1"),
        ("! only a comment\n", "no data"),
    ],
)
def test_touchstone_refuses_what_it_cannot_read(tmp_path, text, match):
    path = tmp_path / "bad.s2p"
    path.write_text(text)
    with pytest.raises(ValueError, match=match):
        read_touchstone(path, TEM())


def test_container_refuses_bad_shapes():
    with pytest.raises(ValueError, match="shape"):
        SParameters(F, np.zeros((3, 2, 2)), TEM())
    with pytest.raises(ValueError, match="increasing"):
        SParameters(F[::-1], np.zeros((22, 2, 2)), TEM())
    with pytest.raises(ValueError, match="cutoff"):
        SParameters(np.array([5e9]), np.zeros((1, 2, 2)), GUIDE)
