"""Reduce a retrieved material to one permittivity and one loss tangent, if it is that simple."""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from metaretrieval.conventions import FloatArray
from metaretrieval.result import RetrievalResult, Verdict

SCHEMA = "metaretrieval.dielectric/1"
FLATNESS = 0.02  # relative change of eps, and distance of mu from one, that a constant may hide
LOSS_FLATNESS = 0.005  # change of the loss tangent that a constant may hide
MAX_STD = 0.05  # relative standard deviation above which the numbers are too uncertain
OUTLIERS = 0.05  # share of the points that may break a limit
FORCEABLE = ("verdict", "mu", "dispersion", "uncertain", "gain", "anisotropy")


class ExportRefused(ValueError):
    """Raised when the target cannot represent the result. ``problems`` says why, by name."""

    def __init__(self, problems: dict[str, str]) -> None:
        self.problems = problems
        lines = [f"  {name}: {text}" for name, text in problems.items()]
        may = [name for name in problems if name in FORCEABLE]
        hint = (
            f"Pass force={tuple(may)!r} to export anyway; the export records it."
            if len(may) == len(problems)
            else "This cannot be forced."
        )
        super().__init__("\n".join(["not a plain dielectric layer:", *lines, hint]))


@dataclass(frozen=True)
class DielectricLayer:
    """A homogeneous nonmagnetic layer that is constant over ``band``.

    The permittivity is ``eps_r (1 - j loss_tangent)`` for exp(+jwt). ``forced`` lists the
    problems that were accepted by hand, each with its reason.
    """

    thickness: float
    eps_r: float
    loss_tangent: float
    band: tuple[float, float]
    source: str = ""
    forced: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        """One line on where the numbers come from."""
        low, high = (f / 1e9 for f in self.band)
        text = f"MetaRetrieval, {low:.4g} to {high:.4g} GHz"
        if self.source:
            text += f", {self.source}"
        if self.forced:
            text += f"; FORCED: {'; '.join(self.forced)}"
        return text

    def save(self, path: str | Path) -> Path:
        """Write the layer and its origin as JSON."""
        out = Path(path)
        out.write_text(json.dumps({"schema": SCHEMA, **asdict(self)}, indent=1) + "\n", "utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> DielectricLayer:
        """Read a file written by ``save``."""
        data: dict[str, Any] = json.loads(Path(path).read_text("utf-8"))
        if data.pop("schema", None) != SCHEMA:
            raise ValueError(f"{path} does not follow {SCHEMA}")
        data["band"], data["forced"] = tuple(data["band"]), tuple(data["forced"])
        return cls(**data)


def as_dielectric(
    result: RetrievalResult,
    *,
    band: tuple[float, float] | None = None,
    force: Collection[str] = (),
) -> DielectricLayer:
    """Export the result as a constant dielectric, or raise ``ExportRefused``.

    Parameters
    ----------
    result
        A retrieval with a chosen branch.
    band
        Lowest and highest frequency in hertz to describe; the whole sweep by default.
    force
        Problems to accept: ``"verdict"``, ``"mu"``, ``"dispersion"``, ``"uncertain"``,
        ``"gain"`` or ``"anisotropy"``. The export records each with its reason. An ambiguous
        branch cannot be forced: choose one with ``result.select(branch)``.
    """
    unknown = set(force) - set(FORCEABLE)
    if unknown:
        raise ValueError(f"cannot force {sorted(unknown)}; known: {', '.join(FORCEABLE)}")
    f = result.frequency
    low, high = (float(f[0]), float(f[-1])) if band is None else band
    inside = (f >= low) & (f <= high)
    if not inside.any():
        raise ValueError(f"no data between {low:g} and {high:g} Hz")
    if result.chosen is None:
        raise ExportRefused({"branch": f"{result.branch_reason} Choose one with select()."})
    eps, mu = result.epsilon[inside], result.mu[inside]
    good = np.isfinite(eps) & np.isfinite(mu)
    if not good.any():
        raise ExportRefused({"empty": "no frequency in the band has a value."})
    problems = _problems(result, inside, good)
    middle = float(np.median(eps.real[good]))
    loss = float(np.median(-eps.imag[good] / eps.real[good])) if middle > 0 else 0.0
    if loss < 0:
        if loss < -LOSS_FLATNESS:
            problems["gain"] = f"the loss tangent is {loss:.3g}; it would be set to zero."
        loss = 0.0
    refused = {name: text for name, text in problems.items() if name not in force}
    if refused:
        raise ExportRefused(refused)
    return DielectricLayer(
        thickness=result.thickness,
        eps_r=middle,
        loss_tangent=loss,
        band=(low, high),
        source=result.sparams.source,
        forced=tuple(f"{name}: {text}" for name, text in problems.items()),
    )


def _problems(result: RetrievalResult, inside: Any, good: Any) -> dict[str, str]:
    """Name everything that a constant dielectric layer cannot express."""

    def part(x: Any) -> Any:
        return x[inside][good]

    def often(broken: FloatArray) -> bool:
        return bool(np.mean(broken) > OUTLIERS)

    eps, mu = part(result.epsilon), part(result.mu)
    eps_std, mu_std = np.abs(part(result.epsilon_std)), np.abs(part(result.mu_std))
    out = {}
    verdicts = [v for v, here in zip(result.verdicts, inside, strict=True) if here]
    bad = [v for v in Verdict if v in verdicts and v is not Verdict.LOCAL_MODEL_SUPPORTED]
    if bad:
        share = sum(v in bad for v in verdicts) / len(verdicts)
        out["verdict"] = f"{share:.0%} of the band is {', '.join(bad)}."
    if result.options.get("period"):
        out["anisotropy"] = (
            "the sample is a structured cell measured at one angle, and the target uses the layer "
            "at every angle. Stacked patches, for one, act on the tangential field only."
        )
    middle = float(np.median(eps.real))
    if middle < 1:
        out["eps"] = f"the permittivity is {middle:.4g}, below that of vacuum."
        return out
    lossy = np.abs(mu.imag) > LOSS_FLATNESS + 3 * mu_std
    if often((np.abs(mu.real - 1) > FLATNESS + 3 * mu_std) | lossy):
        out["mu"] = (
            f"the permeability is {np.median(mu.real):.4g} with loss {-np.median(mu.imag):.3g}, "
            "and the target assumes 1. If the sample is not magnetic, export the result of "
            "retrieve_nonmagnetic()."
        )
    drift = np.abs(eps.real - middle) > middle * FLATNESS + 3 * eps_std
    tangent = -eps.imag / eps.real
    slack = LOSS_FLATNESS + 3 * eps_std / middle
    if often(drift | (np.abs(tangent - np.median(tangent)) > slack)):
        out["dispersion"] = (
            f"the permittivity runs from {eps.real.min():.4g} to {eps.real.max():.4g} and the loss "
            f"tangent from {tangent.min():.3g} to {tangent.max():.3g}. A narrower band may do."
        )
    spread = max(float(np.median(eps_std)) / middle, float(np.median(mu_std)))
    if spread > MAX_STD:
        out["uncertain"] = f"the standard deviation is {spread:.0%} of the value."
    return out
