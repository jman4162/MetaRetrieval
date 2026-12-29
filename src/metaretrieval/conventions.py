"""Physical constants and the one sign convention of the package.

Fields vary as ``exp(+j w t)``. A passive medium has ``Im(eps) <= 0`` and ``Im(mu) <= 0``, a wave
travelling along +z varies as ``exp(-gamma z)`` with ``Re(gamma) >= 0``, and a delay of phase is a
negative angle. Frequencies are in hertz and lengths in metres.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

C0 = 299_792_458.0
ETA0 = 376.730313668

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def decaying(squared: ArrayLike) -> ComplexArray:
    """Root ``gamma`` of ``gamma**2`` that does not grow along the direction of travel.

    A negative real argument, a lossless travelling wave, gives a positive imaginary root.
    """
    z = np.asarray(squared, dtype=np.complex128)
    root = np.sqrt(z)
    flip = (root.real < 0) | ((root.real == 0) & (root.imag < 0))
    return np.asarray(np.where(flip, -root, root), dtype=np.complex128)


def wavenumber(frequency: ArrayLike) -> FloatArray:
    """Free-space wavenumber in radians per metre."""
    out: FloatArray = 2 * np.pi * np.asarray(frequency, dtype=np.float64) / C0
    return out


def from_physics_convention(value: ArrayLike) -> NDArray[Any]:
    """Convert a quantity written for ``exp(-i w t)``, where loss is ``Im(eps) > 0``."""
    return np.conj(np.asarray(value))
