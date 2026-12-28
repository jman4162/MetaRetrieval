"""Which integer branch of the phase is the physical one.

The S-parameters of one slab fix its phase only up to whole turns. For a slab of thickness d,
each extra turn adds ``c / (f d)`` to the index along the direction of travel. The index of a
passive medium also follows from its absorption by the Kramers-Kronig relation. Absorption
inside the band is measured; absorption outside it is not, and is assumed to shift the index by
an amount that does not vary across the band. What is left after subtracting the Kramers-Kronig
index is therefore a constant plus ``c / (f d)`` times the number of turns by which a candidate
is wrong. A straight-line fit gives that number and its standard error.
"""

from __future__ import annotations

import numpy as np

from metaretrieval.conventions import C0, ComplexArray, FloatArray

MAX_OFFSET = 0.25  # turns by which the best candidate may miss a whole number
MIN_LEAD = 0.5  # turns by which the runner-up must be worse
MAX_ERROR = 0.15  # standard error of the estimate, in turns


def kramers_kronig_index(frequency: FloatArray, loss: FloatArray) -> FloatArray:
    """Real index minus one that follows from ``loss = -Im(n)`` inside the band.

    The loss is taken as piecewise linear and falls to zero over a quarter of the band beyond
    each edge, so the edges have no logarithmic singularity.
    """
    margin = (frequency[-1] - frequency[0]) / 4
    x = np.concatenate(
        [[max(frequency[0] - margin, frequency[0] / 2)], frequency, [frequency[-1] + margin]]
    )
    y = np.concatenate([[0.0], loss, [0.0]])
    slope = np.diff(y) / np.diff(x)
    start = y[:-1] - slope * x[:-1]
    f = frequency[:, None]
    near = np.abs(x - f)
    log_near = np.log(np.where(near == 0, 1.0, near))  # cancels between neighbouring segments
    log_far = np.log(x + f)
    first = 0.5 * np.diff(log_near + log_far, axis=1)
    second = np.diff(x) + 0.5 * f * np.diff(log_near - log_far, axis=1)
    out: FloatArray = 2 / np.pi * np.sum(start * first + slope * second, axis=1)
    return out


def turns_off(
    frequency: FloatArray, index: ComplexArray, thickness: float, noise: FloatArray
) -> tuple[float, float]:
    """Number of turns by which this index is wrong, and the standard error of that number.

    ``noise`` is the standard deviation of the real index at each frequency.
    """
    if frequency.size < 4:
        return float("nan"), float("inf")
    left = index.real - 1 - kramers_kronig_index(frequency, -index.imag)
    basis = np.stack([np.ones_like(frequency), C0 / (frequency * thickness)], axis=1)
    weight = 1 / np.hypot(noise, 1e-4 * (1 + np.abs(index)))
    a, b = basis * weight[:, None], left * weight
    covariance = np.linalg.inv(a.T @ a)
    x = covariance @ (a.T @ b)
    misfit = b - a @ x
    excess = max(1.0, float(misfit @ misfit) / (frequency.size - 2))
    # A smooth misfit does not average out over many points, so it is not divided by their number.
    systematic = (excess - 1) * frequency.size / 4
    return float(x[1]), float(np.sqrt(covariance[1, 1] * (1 + systematic)))


def pick(offsets: list[tuple[float, float]]) -> int | None:
    """Position of the one candidate that is a whole number of turns from right, or None."""
    size = np.array([abs(offset) for offset, _ in offsets])
    if not np.all(np.isfinite(size)):
        return None
    order = np.argsort(size)
    best = int(order[0])
    if size[best] > MAX_OFFSET or offsets[best][1] > MAX_ERROR:
        return None
    if len(order) > 1 and size[order[1]] - size[best] < MIN_LEAD:
        return None
    return best
