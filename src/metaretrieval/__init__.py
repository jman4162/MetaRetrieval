"""Effective permittivity and permeability from S-parameters."""

from importlib.metadata import version

from metaretrieval.fitting import FitResult, fit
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
from metaretrieval.result import (
    AmbiguousBranchError,
    Candidate,
    Finding,
    RetrievalResult,
    Verdict,
    load_result,
)
from metaretrieval.retrieval import retrieve, retrieve_nonmagnetic
from metaretrieval.sparams import SParameters, read_touchstone, write_touchstone

__version__ = version("metaretrieval")

__all__ = [
    "TEM",
    "AmbiguousBranchError",
    "Candidate",
    "Debye",
    "Dispersion",
    "DispersionFit",
    "Drude",
    "Finding",
    "FitResult",
    "Fixture",
    "FreeSpace",
    "Layer",
    "Lorentz",
    "RectangularWaveguide",
    "RetrievalResult",
    "SParameters",
    "SplitRing",
    "Stack",
    "Verdict",
    "fit",
    "fit_dispersion",
    "load_result",
    "read_touchstone",
    "retrieve",
    "retrieve_nonmagnetic",
    "write_touchstone",
]
