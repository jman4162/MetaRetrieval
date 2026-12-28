"""Two-port S-parameters of a sample, the corrections they may need, and Touchstone files."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from metaretrieval.conventions import ComplexArray, FloatArray
from metaretrieval.fixtures import Fixture

_UNITS = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


@dataclass(frozen=True, eq=False)
class SParameters:
    """S-parameters ``s[frequency, out, in]`` referred to the two faces of the sample.

    Both ports are normalized to the wave impedance of the air-filled fixture, and reflection is
    that of the tangential electric field: a metal wall gives -1. Every correction returns a new
    object and adds a line to ``corrections``.
    """

    frequency: FloatArray
    s: ComplexArray
    fixture: Fixture
    source: str = ""
    corrections: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        f = np.atleast_1d(np.asarray(self.frequency, dtype=np.float64))
        s = np.asarray(self.s, dtype=np.complex128)
        if f.ndim != 1 or s.shape != (f.size, 2, 2):
            raise ValueError(f"s must have shape ({f.size}, 2, 2), got {s.shape}")
        if not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
            raise ValueError("frequencies must be positive, finite and strictly increasing")
        if f[0] <= self.fixture.cutoff:
            raise ValueError(
                f"{f[0] / 1e9:.4g} GHz is not above the cutoff of {self.fixture} at "
                f"{self.fixture.cutoff / 1e9:.4g} GHz"
            )
        object.__setattr__(self, "frequency", f)
        object.__setattr__(self, "s", s)

    @property
    def s11(self) -> ComplexArray:
        """Reflection at port 1."""
        return np.asarray(self.s[:, 0, 0])

    @property
    def s21(self) -> ComplexArray:
        """Transmission from port 1 to port 2."""
        return np.asarray(self.s[:, 1, 0])

    @property
    def s12(self) -> ComplexArray:
        """Transmission from port 2 to port 1."""
        return np.asarray(self.s[:, 0, 1])

    @property
    def s22(self) -> ComplexArray:
        """Reflection at port 2."""
        return np.asarray(self.s[:, 1, 1])

    @property
    def power(self) -> FloatArray:
        """Reflected plus transmitted power, the larger of the two directions."""
        return np.asarray(np.max(np.sum(np.abs(self.s) ** 2, axis=1), axis=1))

    def shift_planes(self, port1: float, port2: float) -> SParameters:
        """Move the reference planes towards the sample by these lengths of air, in metres."""
        g0 = self.fixture.air_gamma(self.frequency)
        grow = np.exp(g0[:, None] * np.array([port1, port2]))
        note = f"reference planes moved {port1 * 1e3:g} and {port2 * 1e3:g} mm towards the sample"
        return self._corrected(self.s * grow[:, :, None] * grow[:, None, :], note)

    def negate_reflection(self) -> SParameters:
        """Flip the sign of S11 and S22, for data whose short circuit reads +1."""
        return self._corrected(
            self.s * np.array([[-1, 1], [1, -1]]), "sign of S11 and S22 reversed"
        )

    def conjugate(self) -> SParameters:
        """Convert data written for ``exp(-i w t)``."""
        return self._corrected(self.s.conj(), "conjugated from exp(-iwt)")

    def select(
        self, start: float | None = None, stop: float | None = None, every: int = 1
    ) -> SParameters:
        """Keep a band in hertz, and only one point in ``every``."""
        lo = -np.inf if start is None else start
        hi = np.inf if stop is None else stop
        keep = np.flatnonzero((self.frequency >= lo) & (self.frequency <= hi))[::every]
        if keep.size == 0:
            raise ValueError("no points in this band")
        return replace(self, frequency=self.frequency[keep], s=self.s[keep])

    def _corrected(self, s: ComplexArray, note: str) -> SParameters:
        return replace(self, s=s, corrections=(*self.corrections, note))


_CORRECTION = "! correction:"


def read_touchstone(path: str | Path, fixture: Fixture) -> SParameters:
    """Read a two-port Touchstone 1 file.

    The reference impedance in the file is ignored: waveguide and free-space data are normalized
    to the empty fixture, whatever number the instrument writes. Corrections noted by
    ``write_touchstone`` are kept.
    """
    path = Path(path)
    unit, form = 1e9, "MA"
    rows: list[list[float]] = []
    corrections: list[str] = []
    for number, raw in enumerate(path.read_text(encoding="latin-1").splitlines(), 1):
        if raw.startswith(_CORRECTION):
            corrections.append(raw.removeprefix(_CORRECTION).strip())
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            raise ValueError(f"{path.name}: only Touchstone version 1 is supported")
        if line.startswith("#"):
            words = line[1:].upper().split()
            if any(w in ("Y", "Z", "H", "G") for w in words):
                raise ValueError(f"{path.name}: expected S-parameters, got {line!r}")
            unit = next((_UNITS[w] for w in words if w in _UNITS), 1e9)
            form = next((w for w in words if w in ("RI", "MA", "DB")), "MA")
            continue
        values = [float(x) for x in re.split(r"[\s,]+", line)]
        if len(values) != 9:
            raise ValueError(f"{path.name}, line {number}: a two-port row has 9 numbers")
        rows.append(values)
    if not rows:
        raise ValueError(f"{path.name}: no data")
    table = np.array(rows)
    a, b = table[:, 1::2], table[:, 2::2]
    if form == "RI":
        flat = a + 1j * b
    else:
        flat = (a if form == "MA" else 10 ** (a / 20)) * np.exp(1j * np.radians(b))
    # A two-port row lists S11, S21, S12, S22.
    s = flat.reshape(-1, 2, 2).transpose(0, 2, 1)
    return SParameters(
        table[:, 0] * unit, s, fixture, source=path.name, corrections=tuple(corrections)
    )


def write_touchstone(
    path: str | Path,
    data: SParameters,
    form: Literal["RI", "MA", "DB"] = "RI",
    comment: str = "",
) -> Path:
    """Write a Touchstone 1 file, with the fixture and every correction as comments."""
    out = Path(path)
    if out.suffix.lower() != ".s2p":
        out = out.with_name(out.name + ".s2p")
    notes = [*comment.splitlines(), f"fixture: {data.fixture}"]
    notes.append("normalized to the air-filled fixture; the 50 below is a placeholder")
    lines = [f"! {note}" for note in notes]
    lines += [f"{_CORRECTION} {text}" for text in data.corrections] + [f"# Hz S {form} R 50"]
    for f, matrix in zip(data.frequency, data.s, strict=True):
        flat = matrix.T.ravel()
        if form == "RI":
            pairs = [(v.real, v.imag) for v in flat]
        else:
            size = np.abs(flat)
            size = 20 * np.log10(np.maximum(size, 1e-300)) if form == "DB" else size
            pairs = list(zip(size, np.degrees(np.angle(flat)), strict=True))
        lines.append(" ".join([repr(float(f)), *(f"{float(x)!r} {float(y)!r}" for x, y in pairs)]))
    out.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return out
