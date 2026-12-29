"""Which integer branch of the phase is the physical one.

The S-parameters of one slab fix its phase only up to whole turns. Every branch gives a
permittivity and a permeability that reproduce the data, and only one pair is the material.

Two facts tell them apart. The real part of each quantity follows from its loss by the
Kramers-Kronig relation: loss inside the band is measured, and loss outside it can add only a
constant and something that *rises* with frequency, because the loss of a passive material is
never negative. A turn too many adds a term that *falls* with frequency, about as 1/f. A branch
with too many turns is therefore impossible, while one with too few looks like a material with
strong absorption outside the band, in both quantities at once.

Two tests follow:

- Permeability: it is one across the band, as far as the noise can tell.
- Dispersion: neither quantity falls, at least one needs no absorption outside the band, and
  neither shows gain.

The one branch with a permeability of one is chosen if its dispersion fits as well, or if the
band is wide enough that no other branch could imitate it. Otherwise a branch is chosen only if
it alone passes either test, the dispersion of every other branch misses by half a turn, and the
highest frequency is at least 1.28 times the lowest: in a narrower band 1/f looks like any slope.

Gain keeps a branch from passing but does not rule it out. Reference planes a fraction of a
millimetre off, or a cell that is not homogeneous, give apparent gain on the true branch.

The dispersion test is wrong for a magnetic material with strong absorption outside the band in
both quantities, which one thickness cannot settle.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from metaretrieval.conventions import ComplexArray, FloatArray

MAX_OFFSET = 0.15  # turns by which the best candidate may miss a whole number
MIN_LEAD = 0.5  # turns by which every other candidate must miss
EXACT = 0.03  # turns by which the permeability of a nonmagnetic sample may be off without noise
MAX_ERROR = 0.15  # standard error of the estimate, in turns
MIN_BAND = 0.25  # log of the frequency ratio below which the dispersion alone decides nothing
REACH = 10.0  # the loss is continued this many times below and above the band
TAILS = (0.0, 2.0, 20.0)  # steepest power laws tried for the loss beyond the band
_TAIL = 24


def _transform(x: FloatArray, y: FloatArray, frequency: FloatArray) -> FloatArray:
    """Kramers-Kronig integral of a piecewise linear loss ``y(x)``."""
    out: FloatArray = _kernel(x.tobytes(), frequency.tobytes()) @ y
    return out


@lru_cache(maxsize=16)
def _kernel(nodes: bytes, frequencies: bytes) -> FloatArray:
    """Matrix that takes the loss at the nodes to the real part at the frequencies."""
    x, f = np.frombuffer(nodes), np.frombuffer(frequencies)[:, None]
    near = np.abs(x - f)
    log_near = np.log(np.where(near == 0, 1.0, near))  # cancels between neighbouring segments
    log_far = np.log(x + f)
    level = 0.5 * np.diff(log_near + log_far, axis=1)
    slope = np.diff(x) + 0.5 * f * np.diff(log_near - log_far, axis=1)
    right = (slope - x[:-1] * level) / np.diff(x)
    out = np.zeros((f.size, x.size))
    out[:, :-1] += level - right
    out[:, 1:] += right
    return 2 / np.pi * out


def _edge(frequency: FloatArray, loss: FloatArray, end: int) -> tuple[float, float]:
    """Loss at one edge of the band and its power of the frequency there."""
    count = max(3, frequency.size // 10)
    near = slice(None, count) if end == 0 else slice(-count, None)
    wide = slice(None, 3 * count) if end == 0 else slice(-3 * count, None)
    level = float(np.mean(loss[near]))
    if level <= 0:
        return level, 0.0
    x, y = np.log(frequency[wide]), loss[wide] / level
    slope = float(np.polyfit(x - x.mean(), y, 1)[0])
    return level, slope


def real_part(frequency: FloatArray, loss: FloatArray, steepest: float = 0.0) -> FloatArray:
    """Real part minus one that goes with ``loss = -Im``, up to loss that was not measured.

    Beyond the band the loss goes on as the power law it follows at each edge, with the exponent
    held within ``steepest`` of zero. The default keeps its value at the edge.
    """
    low = np.geomspace(frequency[0] / REACH, frequency[0], _TAIL + 1)[:-1]
    high = np.geomspace(frequency[-1], frequency[-1] * REACH, _TAIL + 1)[1:]
    (y0, p0), (y1, p1) = _edge(frequency, loss, 0), _edge(frequency, loss, 1)
    p0, p1 = (float(np.clip(p, -steepest, steepest)) for p in (p0, p1))
    # A loss that grows away from the band may not grow for long: at most a factor of three.
    below = y0 * np.minimum((low / frequency[0]) ** p0, 3.0)
    above = y1 * np.minimum((high / frequency[-1]) ** p1, 3.0)
    x = np.concatenate([[low[0] / 2], low, frequency, high, [2 * high[-1]]])
    y = np.concatenate([[0.0], below, loss, above, [0.0]])
    return _transform(x, y, frequency)


def _scatter(y: FloatArray) -> float:
    """Noise of a smooth curve, from its second differences."""
    return float(np.std(np.diff(y, 2)) / np.sqrt(6)) if y.size > 4 else 0.0


def _extra_dispersion(
    frequency: FloatArray, value: ComplexArray, step: ComplexArray, std: FloatArray
) -> tuple[float, float]:
    """Rise that needs loss outside the band, in turns, and its standard error.

    ``step`` is the change of ``value`` per extra turn, ``std`` the spread of its real part.
    """
    ones = np.ones_like(frequency)
    weight = 1 / np.hypot(std, 1e-4 * (1 + np.abs(value)))
    rises, errors = [], []
    for steepest in TAILS:
        left = value.real - real_part(frequency, -value.imag, steepest)
        turn = step.real - real_part(frequency, -step.imag, steepest)
        centred = turn - np.mean(turn)
        falls = float(np.sum(centred * (frequency - np.mean(frequency)))) < 0
        basis = np.stack([ones, turn], axis=1) * weight[:, None]
        covariance = np.linalg.pinv(basis.T @ basis)
        solve = covariance @ (basis.T * weight)
        fit = solve @ left
        misfit = (left - fit[0] - fit[1] * turn) * weight
        excess = max(1.0, float(misfit @ misfit) / (frequency.size - 2))
        # A smooth misfit does not average out over many points.
        variance = covariance[1, 1] * (1 + (excess - 1) * frequency.size / 4)
        # Noise of the loss moves the level that is continued beyond each edge.
        level = _scatter(value.imag) / np.sqrt(max(3, frequency.size // 10))
        for tail in _tails(frequency):
            variance += float(solve[1] @ tail * level) ** 2
        rises.append(float(-fit[1] if falls else fit[1]))
        errors.append(float(np.sqrt(variance)))
    middle = len(TAILS) // 2
    return rises[middle], float(np.hypot(errors[middle], max(rises) - min(rises)))


def _tails(frequency: FloatArray) -> list[FloatArray]:
    """Real part that goes with unit loss beyond the lower and the upper edge."""
    low, high = frequency[0], frequency[-1]
    gap = (high - low) / (frequency.size - 1)
    out = []
    for x in ([low / REACH, low - gap, low], [high, high + gap, high * REACH]):
        y = [1.0, 1.0, 0.0] if x[-1] == low else [0.0, 1.0, 1.0]
        out.append(_transform(np.array(x), np.array(y), frequency))
    return out


def floor_above_vacuum(
    frequency: FloatArray, value: ComplexArray, std: FloatArray
) -> tuple[float, float]:
    """Mean slope of f^2 (value - 1) over f^2, less the loss in the band, and its standard error.

    Loss at a frequency g outside the band adds c g / (g^2 - f^2) to the real part, and f^2 times
    that rises with f on either side of g. So the slope of a passive material is not negative: its
    real part may be below one only while it rises. For a constant the slope is the constant less
    one.
    """
    good = np.isfinite(value) & np.isfinite(std)
    f, value, std = frequency[good], value[good], std[good]
    if f.size < 6:
        return float("nan"), float("inf")
    square = (f / f[f.size // 2]) ** 2
    rest = square * (value.real - 1 - _transform(f, -value.imag, f))
    # The end points are left out: the integral over the band alone diverges there.
    x, y = square[1:-1], rest[1:-1]
    weight = 1 / (x * np.hypot(std[1:-1], 1e-4 * (1 + np.abs(value[1:-1])))) ** 2
    weight /= weight.sum()
    centred = x - weight @ x
    spread = float(weight @ centred**2)
    slope = float(weight @ (centred * y)) / spread
    off = y - weight @ y - slope * centred
    variance = float(weight**2 @ (centred * off) ** 2) / spread**2
    # A smooth misfit does not average out over many points.
    alike = float(np.clip(off[1:] @ off[:-1] / max(off @ off, 1e-300), 0, 1 - 4 / x.size))
    return slope, float(np.sqrt(variance * (1 + alike) / (1 - alike)))


def turns_off(
    frequency: FloatArray,
    values: Sequence[ComplexArray],
    steps: Sequence[ComplexArray],
    stds: Sequence[FloatArray],
) -> tuple[float, float]:
    """How far a branch is from the rule above, in turns, and the standard error.

    Positive: a quantity falls with frequency, so there are too many turns. Negative: both need
    loss outside the band, so there are too few. ``values`` holds the permittivity, and the
    permeability unless it was assumed.
    """
    if frequency.size < 4:
        return float("nan"), float("inf")
    found = [
        _extra_dispersion(frequency, v, s, e) for v, s, e in zip(values, steps, stds, strict=True)
    ]
    least = min(rise for rise, _ in found)
    # The other quantity could be the smaller one if its error is large.
    lowest = min(rise - error for rise, error in found)
    return -least, least - lowest


def nonmagnetic_off(mu: ComplexArray, step: ComplexArray, std: ComplexArray) -> tuple[float, float]:
    """Return how far the permeability is from one, and how far noise alone would put it, in turns.

    Four fifths of the points lie closer than this. The rest may be badly conditioned, as where
    the slab is half a wavelength thick, or sit on a narrow magnetic resonance.
    """
    off, noise = (np.quantile(np.abs(x / step), 0.8) for x in (mu - 1, std))
    return float(off), float(noise)


@dataclass(frozen=True)
class Evidence:
    """What speaks for and against one branch.

    ``off`` and ``error`` come from the dispersion, ``nonmagnetic`` and ``noise`` from the
    permeability, all in turns.
    """

    off: float
    error: float
    nonmagnetic: float
    noise: float
    gain: bool

    @property
    def tolerance(self) -> float:
        """How far from one the permeability of a nonmagnetic material may come out."""
        return min(MAX_OFFSET, max(EXACT, 3 * self.noise))

    @property
    def is_nonmagnetic(self) -> bool:
        """Whether the permeability is one as far as the data can tell."""
        return self.nonmagnetic <= self.tolerance

    @property
    def plain(self) -> bool:
        """Whether the dispersion fits: nothing falls, and one quantity explains itself."""
        return abs(self.off) <= MAX_OFFSET and self.error <= MAX_ERROR and not self.gain

    @property
    def fails(self) -> bool:
        """Whether this is clearly not the material."""
        far = abs(self.off) - self.error >= MIN_LEAD
        return far and not self.is_nonmagnetic


def pick(evidence: Sequence[Evidence], bandwidth: float) -> int | None:
    """Position of the branch the evidence singles out, or None.

    ``bandwidth`` is the logarithm of the highest over the lowest frequency. An extra turn makes
    a constant permeability vary by about that much of a turn across the band, so one that is
    constant to well within it is not the result of a wrong branch.
    """
    if all(e.gain for e in evidence):
        # Misplaced reference planes and structured cells do this. It says nothing here.
        evidence = [replace(e, gain=False) for e in evidence]
    one = [i for i, e in enumerate(evidence) if e.is_nonmagnetic]
    if len(one) == 1:
        e = evidence[one[0]]
        if e.plain or e.tolerance <= bandwidth / 4:
            return one[0]
    passing = [i for i, e in enumerate(evidence) if e.plain or e.is_nonmagnetic]
    if len(passing) != 1 or bandwidth < MIN_BAND:
        return None
    others = (e for i, e in enumerate(evidence) if i != passing[0])
    return passing[0] if all(e.fails for e in others) else None
