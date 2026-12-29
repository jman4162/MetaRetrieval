"""Materials for EdgeFEM's mesh regions, and its S-parameters as input.

EdgeFEM uses exp(+jwt) as well, takes any complex permittivity and permeability, and is solved
one frequency at a time, so dispersion and magnetism pass through unchanged.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from metaretrieval.fixtures import TEM, Fixture
from metaretrieval.interop.dielectric import ExportRefused
from metaretrieval.materials import Dispersion
from metaretrieval.result import RetrievalResult, Verdict
from metaretrieval.sparams import SParameters


def set_region(
    params: Any,
    tag: int,
    material: RetrievalResult | tuple[Dispersion, Dispersion],
    *,
    force: Collection[str] = (),
) -> tuple[complex, complex]:
    """Give the mesh region ``tag`` the material at the frequency of ``params.omega``.

    ``params`` is a ``pyedgefem.MaxwellParams``. ``material`` is a retrieval, interpolated
    between its frequencies, or a pair of dispersion models for eps and mu. A frequency outside
    the sweep is refused, and so is a verdict other than ``LOCAL_MODEL_SUPPORTED`` unless
    ``force`` contains ``"verdict"``. Returns the two values that were set.
    """
    f = float(params.omega) / (2 * np.pi)
    if isinstance(material, RetrievalResult):
        eps, mu = _at(material, f, "verdict" in force)
    else:
        eps, mu = (complex(m(np.array([f]))[0]) for m in material)
    params.set_eps_r_region(tag, eps)
    params.set_mu_r_region(tag, mu)
    return eps, mu


def _at(result: RetrievalResult, f: float, forced: bool) -> tuple[complex, complex]:
    known = result.frequency
    if result.chosen is None:
        raise ExportRefused({"branch": f"{result.branch_reason} Choose one with select()."})
    if not known[0] * (1 - 1e-12) <= f <= known[-1] * (1 + 1e-12):
        raise ExportRefused(
            {"band": f"{f:.6g} Hz is outside the data, {known[0]:.6g} to {known[-1]:.6g} Hz."}
        )
    right = int(np.clip(np.searchsorted(known, f), 1, known.size - 1))
    near = [i for i in (right - 1, right) if abs(known[i] - f) < known[right] - known[right - 1]]
    worst = {result.verdicts[i] for i in near} - {Verdict.LOCAL_MODEL_SUPPORTED}
    if worst and not forced:
        raise ExportRefused({"verdict": f"at {f:.6g} Hz it is {', '.join(sorted(worst))}."})
    out = []
    for values in (result.epsilon, result.mu):
        if not np.all(np.isfinite(values[near])):
            raise ExportRefused({"empty": f"there is no value at {f:.6g} Hz."})
        good = np.isfinite(values)
        re, im = (np.interp(f, known[good], part[good]) for part in (values.real, values.imag))
        out.append(complex(re, im))
    return out[0], out[1]


def from_sweep(
    frequency: ArrayLike,
    matrices: Iterable[ArrayLike],
    *,
    air: tuple[float, float] = (0.0, 0.0),
    fixture: Fixture | None = None,
    source: str = "EdgeFEM",
) -> SParameters:
    """Collect the 2 by 2 matrices of a sweep and move the ports to the faces of the sample.

    ``matrices`` holds what ``calculate_sparams_eigenmode`` or ``calculate_sparams_floquet``
    returned at each frequency. ``air`` is the distance in metres from port 1 and from port 2 to
    the sample.
    """
    s = np.array([np.asarray(m, dtype=np.complex128) for m in matrices])
    out = SParameters(np.asarray(frequency, dtype=np.float64), s, fixture or TEM(), source=source)
    return out.shift_planes(*air) if any(air) else out
