"""What surrounds the sample: a TEM cell, free space at an angle, or a rectangular waveguide."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from metaretrieval.conventions import C0, ComplexArray, FloatArray, decaying, wavenumber

Polarization = Literal["TE", "TM"]

# Inner width in millimetres of the EIA rectangular waveguides.
WR_WIDTH_MM = {
    "WR-430": 109.22,
    "WR-340": 86.36,
    "WR-284": 72.136,
    "WR-229": 58.166,
    "WR-187": 47.549,
    "WR-159": 40.386,
    "WR-137": 34.849,
    "WR-112": 28.499,
    "WR-90": 22.86,
    "WR-75": 19.05,
    "WR-62": 15.799,
    "WR-51": 12.954,
    "WR-42": 10.668,
    "WR-34": 8.636,
    "WR-28": 7.112,
    "WR-22": 5.690,
    "WR-19": 4.775,
    "WR-15": 3.759,
    "WR-12": 3.099,
    "WR-10": 2.540,
}


@dataclass(frozen=True)
class Fixture:
    """Air-filled surroundings that carry one mode with a known transverse wavenumber."""

    @property
    def polarization(self) -> Polarization:
        """``"TE"`` or ``"TM"``; the two are the same at normal incidence."""
        return "TE"

    @property
    def cutoff(self) -> float:
        """Frequency in hertz below which the mode does not travel."""
        return 0.0

    def transverse_wavenumber(self, frequency: FloatArray) -> FloatArray:
        """Wavenumber across the direction of travel, in radians per metre."""
        return np.zeros_like(frequency)

    def air_gamma(self, frequency: FloatArray) -> ComplexArray:
        """Propagation constant of the mode in air."""
        kt = self.transverse_wavenumber(frequency)
        return decaying(kt**2 - wavenumber(frequency) ** 2)

    def gamma(self, frequency: FloatArray, eps: ComplexArray, mu: ComplexArray) -> ComplexArray:
        """Propagation constant of the mode in a filled section.

        Power flows away from the source. In a lossless medium with negative permittivity and
        permeability the phase then runs backwards, and the root is ``-j beta``.
        """
        kt = self.transverse_wavenumber(frequency)
        root = decaying(kt**2 - eps * mu * wavenumber(frequency) ** 2)
        carries = eps if self.polarization == "TM" else mu
        return np.where((root.real == 0) & (carries.real < 0), -root, root)

    def impedance(
        self, frequency: FloatArray, gamma: ComplexArray, eps: ComplexArray, mu: ComplexArray
    ) -> ComplexArray:
        """Wave impedance of a filled section over that of the air-filled one."""
        g0 = self.air_gamma(frequency)
        out = gamma / (eps * g0) if self.polarization == "TM" else mu * g0 / gamma
        return np.asarray(out, dtype=np.complex128)

    def material(
        self, frequency: FloatArray, gamma: ComplexArray, z: ComplexArray
    ) -> tuple[ComplexArray, ComplexArray]:
        """Permittivity and permeability that give this propagation constant and impedance."""
        g0 = self.air_gamma(frequency)
        square = (self.transverse_wavenumber(frequency) ** 2 - gamma**2) / wavenumber(
            frequency
        ) ** 2
        if self.polarization == "TM":
            eps = gamma / (z * g0)
            return eps, square / eps
        mu = z * gamma / g0
        return square / mu, mu

    def to_dict(self) -> dict[str, Any]:
        """Plain description for the JSON files."""
        return {"kind": "tem"}


@dataclass(frozen=True)
class TEM(Fixture):
    """Normal incidence: free space, a coaxial line, or a unit cell between PEC and PMC walls."""

    def __str__(self) -> str:
        return "TEM"


@dataclass(frozen=True)
class FreeSpace(Fixture):
    """A plane wave at angle ``theta`` in radians from the normal."""

    theta: float
    pol: Polarization = "TE"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.theta) and 0 <= self.theta < math.pi / 2):
            raise ValueError(f"theta must lie in [0, pi/2) radians, got {self.theta}")
        if self.pol not in ("TE", "TM"):
            raise ValueError(f'pol must be "TE" or "TM", got {self.pol!r}')

    def __str__(self) -> str:
        return f"free space, {math.degrees(self.theta):g}° {self.pol}"

    @property
    def polarization(self) -> Polarization:
        """Polarization of the plane wave."""
        return self.pol

    def transverse_wavenumber(self, frequency: FloatArray) -> FloatArray:
        """Wavenumber along the face of the sample."""
        return np.asarray(wavenumber(frequency) * math.sin(self.theta), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Plain description for the JSON files."""
        return {"kind": "free_space", "theta": self.theta, "pol": self.pol}


@dataclass(frozen=True)
class RectangularWaveguide(Fixture):
    """The TE10 mode of a rectangular waveguide of inner width ``width`` in metres."""

    width: float
    name: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.width) and self.width > 0):
            raise ValueError(f"waveguide width must be positive, got {self.width}")

    @classmethod
    def standard(cls, name: str) -> RectangularWaveguide:
        """Look up an EIA size such as ``"WR-90"``."""
        match = re.fullmatch(r"WR[-_ ]?(\d+)", name.strip().upper())
        key = f"WR-{match[1]}" if match else name
        if key not in WR_WIDTH_MM:
            raise ValueError(f"unknown waveguide {key}; known: {', '.join(WR_WIDTH_MM)}")
        return cls(WR_WIDTH_MM[key] * 1e-3, key)

    def __str__(self) -> str:
        return self.name or f"waveguide {self.width * 1e3:g} mm"

    @property
    def cutoff(self) -> float:
        """Cutoff frequency of TE10 in hertz."""
        return C0 / (2 * self.width)

    def transverse_wavenumber(self, frequency: FloatArray) -> FloatArray:
        """``pi / width`` at every frequency."""
        return np.full_like(frequency, math.pi / self.width)

    def to_dict(self) -> dict[str, Any]:
        """Plain description for the JSON files."""
        return {"kind": "rectangular_waveguide", "width": self.width, "name": self.name}


def fixture_from_dict(data: dict[str, Any]) -> Fixture:
    """Inverse of ``Fixture.to_dict``."""
    kind = data.get("kind")
    if kind == "tem":
        return TEM()
    if kind == "free_space":
        return FreeSpace(float(data["theta"]), data["pol"])
    if kind == "rectangular_waveguide":
        return RectangularWaveguide(float(data["width"]), str(data.get("name", "")))
    raise ValueError(f"unknown fixture kind {kind!r}")
