"""Effective permittivity and permeability from S-parameters."""

from importlib.metadata import version

from metaretrieval.fixtures import TEM, Fixture, FreeSpace, RectangularWaveguide
from metaretrieval.forward import Layer, Stack
from metaretrieval.materials import (
    Debye,
    Dispersion,
    DispersionFit,
    Drude,
    Lorentz,
    SplitRing,
    fit_dispersion,
)
from metaretrieval.sparams import SParameters, read_touchstone, write_touchstone

__version__ = version("metaretrieval")

__all__ = [
    "TEM",
    "Debye",
    "Dispersion",
    "DispersionFit",
    "Drude",
    "Fixture",
    "FreeSpace",
    "Layer",
    "Lorentz",
    "RectangularWaveguide",
    "SParameters",
    "SplitRing",
    "Stack",
    "fit_dispersion",
    "read_touchstone",
    "write_touchstone",
]
