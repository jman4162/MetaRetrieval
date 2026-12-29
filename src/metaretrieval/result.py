"""What a retrieval returns: every candidate, the choice between them, and how far to trust it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from metaretrieval.conventions import ComplexArray, FloatArray
from metaretrieval.fixtures import fixture_from_dict
from metaretrieval.forward import slab_scattering
from metaretrieval.sparams import SParameters

if TYPE_CHECKING:
    from matplotlib.figure import Figure

SCHEMA = "metaretrieval.result/1"


class Verdict(StrEnum):
    """How far the retrieved numbers can be used, from best to worst."""

    LOCAL_MODEL_SUPPORTED = "LOCAL_MODEL_SUPPORTED"
    EFFECTIVE_SLAB_ONLY = "EFFECTIVE_SLAB_ONLY"
    ILL_CONDITIONED = "ILL_CONDITIONED"
    UNDERDETERMINED = "UNDERDETERMINED"
    MULTIMODE_OR_NONLOCAL = "MULTIMODE_OR_NONLOCAL"
    AMBIGUOUS_BRANCH = "AMBIGUOUS_BRANCH"
    INCONSISTENT_DATA = "INCONSISTENT_DATA"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"

    @property
    def meaning(self) -> str:
        """One sentence for people."""
        return _MEANING[self]


_MEANING = {
    Verdict.LOCAL_MODEL_SUPPORTED: "Nothing in the data contradicts a homogeneous material.",
    Verdict.EFFECTIVE_SLAB_ONLY: "The numbers reproduce this slab, but are not shown to be a "
    "material that keeps its values at another thickness.",
    Verdict.ILL_CONDITIONED: "Small errors in the S-parameters give large errors here.",
    Verdict.UNDERDETERMINED: "Two different explanations fit the data equally well.",
    Verdict.MULTIMODE_OR_NONLOCAL: "The cell is too large for one effective wave.",
    Verdict.AMBIGUOUS_BRANCH: "More than one phase branch fits.",
    Verdict.INCONSISTENT_DATA: "No symmetric passive slab gives these S-parameters.",
    Verdict.INSUFFICIENT_DATA: "There is too little signal to retrieve anything.",
}
ORDER = list(Verdict)


class AmbiguousBranchError(ValueError):
    """Raised when one answer is asked for and several fit."""


@dataclass(frozen=True)
class Finding:
    """Something the user should know, and the frequencies it applies to."""

    code: str
    message: str
    verdict: Verdict
    where: tuple[bool, ...] | None = field(default=None, repr=False)


@dataclass(frozen=True, eq=False)
class Candidate:
    """One branch: the material that reproduces the data with this number of extra turns.

    ``turns_off`` and ``turns_error`` come from the dispersion, ``nonmagnetic_off`` is the
    distance of the permeability from one and ``nonmagnetic_noise`` what noise alone would give,
    all in turns; see ``metaretrieval.branches``.
    """

    branch: int
    gamma: ComplexArray
    impedance: ComplexArray
    epsilon: ComplexArray
    mu: ComplexArray
    index: ComplexArray
    turns_off: float
    turns_error: float
    nonmagnetic_off: float
    nonmagnetic_noise: float
    gain: bool
    misfit: float


@dataclass(frozen=True, eq=False)
class RetrievalResult:
    """Effective material of a slab.

    ``epsilon``, ``mu``, ``index`` and ``impedance`` belong to the chosen branch and raise
    ``AmbiguousBranchError`` when there is none. The real part of each ``_std`` array is the
    standard deviation of the real part, its imaginary part that of the imaginary part.
    """

    sparams: SParameters
    thickness: float
    method: Literal["general", "nonmagnetic"]
    candidates: tuple[Candidate, ...]
    chosen: int | None
    branch_reason: str
    findings: tuple[Finding, ...]
    options: dict[str, Any]
    stds: tuple[tuple[ComplexArray, ComplexArray], ...]
    second: tuple[SParameters, float] | None = None

    @property
    def frequency(self) -> FloatArray:
        """Frequencies in hertz."""
        return self.sparams.frequency

    @property
    def best(self) -> Candidate:
        """The chosen candidate."""
        if self.chosen is None:
            names = ", ".join(str(c.branch) for c in self.likeliest())
            raise AmbiguousBranchError(
                f"{self.branch_reason} Likeliest branches: {names}. Pass a second thickness, a "
                "wider band or a thinner sample, or pick one with select(branch)."
            )
        return self.candidates[self.chosen]

    def likeliest(self, count: int = 3) -> list[Candidate]:
        """Return the candidates that come nearest to passing either test of the branch."""

        def distance(c: Candidate) -> float:
            off = abs(c.turns_off) + c.turns_error + (1.0 if c.gain else 0.0)
            return min(off if np.isfinite(off) else 1e9, c.nonmagnetic_off)

        return sorted(self.candidates, key=distance)[:count]

    @property
    def epsilon(self) -> ComplexArray:
        """Relative permittivity."""
        return self.best.epsilon

    @property
    def mu(self) -> ComplexArray:
        """Relative permeability."""
        return self.best.mu

    @property
    def index(self) -> ComplexArray:
        """Refractive index."""
        return self.best.index

    @property
    def impedance(self) -> ComplexArray:
        """Wave impedance over that of the empty fixture."""
        return self.best.impedance

    @property
    def epsilon_std(self) -> ComplexArray:
        """Standard deviation of the permittivity."""
        _ = self.best
        assert self.chosen is not None
        return self.stds[self.chosen][0]

    @property
    def mu_std(self) -> ComplexArray:
        """Standard deviation of the permeability."""
        _ = self.best
        assert self.chosen is not None
        return self.stds[self.chosen][1]

    @property
    def has_uncertainty(self) -> bool:
        """Whether any input error was given."""
        return any(self.options.get(k, 0) > 0 for k in ("noise", "thickness_std", "plane_std"))

    @property
    def verdicts(self) -> tuple[Verdict, ...]:
        """Worst verdict of all findings at each frequency."""
        worst = np.zeros(self.frequency.size, dtype=int)
        for finding in self.findings:
            here = slice(None) if finding.where is None else np.array(finding.where, dtype=bool)
            worst[here] = np.maximum(worst[here], ORDER.index(finding.verdict))
        return tuple(ORDER[i] for i in worst)

    @property
    def verdict(self) -> Verdict:
        """Worst verdict that covers at least a tenth of the points."""
        verdicts = self.verdicts
        for verdict in reversed(ORDER):
            if verdicts.count(verdict) >= max(1, len(verdicts) / 10):
                return verdict
        return Verdict.LOCAL_MODEL_SUPPORTED

    def verdict_mask(self, *accepted: Verdict) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """True at the frequencies with one of these verdicts."""
        return np.array([v in accepted for v in self.verdicts], dtype=np.bool_)

    def select(self, branch: int) -> RetrievalResult:
        """Choose a branch by hand and run every check on it, as ``retrieve(branch=...)`` does.

        The choice is recorded in ``branch_reason``.
        """
        from metaretrieval import retrieval

        method: Any = retrieval.retrieve
        if self.method == "nonmagnetic":
            method = retrieval.retrieve_nonmagnetic
        return cast(
            RetrievalResult,
            method(self.sparams, self.thickness, second=self.second, branch=branch, **self.options),
        )

    def refit(self) -> SParameters:
        """S-parameters of a slab made of the retrieved material."""
        with np.errstate(invalid="ignore"):  # frequencies without a value stay without one
            r, t = slab_scattering(self.best.gamma, self.best.impedance, self.thickness)
        s = np.stack([np.stack([r, t], axis=-1), np.stack([t, r], axis=-1)], axis=-1)
        return SParameters(self.frequency, s, self.sparams.fixture, source="refit")

    def plot(self, kind: str = "material", **options: Any) -> Figure:
        """Draw ``"material"``, ``"sparams"``, ``"branches"``, ``"verdict"`` or ``"summary"``."""
        from metaretrieval import viz

        return viz.plot(self, kind, **options)

    def report(self, path: str | Path, title: str = "") -> Path:
        """Write a self-contained interactive HTML page."""
        from metaretrieval.viz.report import write_report

        return write_report(self, path, title)

    def to_dict(self) -> dict[str, Any]:
        """Everything as plain numbers and strings, ready for JSON."""
        return {
            "schema": SCHEMA,
            "convention": "exp(+jwt)",
            "method": self.method,
            **_sample(self.sparams, self.thickness),
            "options": self.options,
            "second": None if self.second is None else _sample(*self.second),
            "verdict": str(self.verdict),
            "verdict_meaning": self.verdict.meaning,
            "verdicts": [str(v) for v in self.verdicts],
            "findings": [
                {
                    "code": f.code,
                    "message": f.message,
                    "verdict": str(f.verdict),
                    "points": None if f.where is None else np.flatnonzero(f.where).tolist(),
                }
                for f in self.findings
            ],
            "chosen_branch": None if self.chosen is None else self.best.branch,
            "branch_reason": self.branch_reason,
            "candidates": [
                {
                    "branch": c.branch,
                    "turns_off": _finite(c.turns_off),
                    "turns_error": _finite(c.turns_error),
                    "nonmagnetic_off": _finite(c.nonmagnetic_off),
                    "nonmagnetic_noise": _finite(c.nonmagnetic_noise),
                    "gain": c.gain,
                    "misfit": _finite(c.misfit),
                    "epsilon": _pack(c.epsilon),
                    "mu": _pack(c.mu),
                    "index": _pack(c.index),
                    "impedance": _pack(c.impedance),
                    "gamma": _pack(c.gamma),
                    "epsilon_std": _pack(std[0]),
                    "mu_std": _pack(std[1]),
                }
                for c, std in zip(self.candidates, self.stds, strict=True)
            ],
        }

    def save(self, path: str | Path) -> Path:
        """Write the result as one JSON file."""
        out = Path(path)
        out.write_text(json.dumps(self.to_dict(), allow_nan=False, indent=1) + "\n")
        return out


def load_result(path: str | Path) -> RetrievalResult:
    """Read a file written by ``RetrievalResult.save``."""
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"expected schema {SCHEMA}, got {data.get('schema')!r}")
    sparams, thickness = _from_sample(data)
    candidates = tuple(
        Candidate(
            c["branch"],
            gamma=_unpack(c["gamma"]),
            impedance=_unpack(c["impedance"]),
            epsilon=_unpack(c["epsilon"]),
            mu=_unpack(c["mu"]),
            index=_unpack(c["index"]),
            turns_off=_number(c["turns_off"]),
            turns_error=_number(c["turns_error"]),
            nonmagnetic_off=_number(c["nonmagnetic_off"]),
            nonmagnetic_noise=_number(c["nonmagnetic_noise"]),
            gain=c["gain"],
            misfit=_number(c["misfit"]),
        )
        for c in data["candidates"]
    )
    findings = []
    for item in data["findings"]:
        where = None
        if item["points"] is not None:
            mask = np.zeros(sparams.frequency.size, dtype=bool)
            mask[item["points"]] = True
            where = tuple(mask.tolist())
        findings.append(Finding(item["code"], item["message"], Verdict(item["verdict"]), where))
    branches = [c.branch for c in candidates]
    chosen = data["chosen_branch"]
    return RetrievalResult(
        sparams,
        thickness,
        data["method"],
        candidates,
        None if chosen is None else branches.index(chosen),
        data["branch_reason"],
        tuple(findings),
        data["options"],
        tuple((_unpack(c["epsilon_std"]), _unpack(c["mu_std"])) for c in data["candidates"]),
        None if data["second"] is None else _from_sample(data["second"]),
    )


def _sample(sparams: SParameters, thickness: float) -> dict[str, Any]:
    """Return one measured sample as plain numbers and strings."""
    return {
        "thickness_m": thickness,
        "fixture": sparams.fixture.to_dict(),
        "source": sparams.source,
        "corrections": list(sparams.corrections),
        "frequency_hz": sparams.frequency.tolist(),
        "s": _pack(sparams.s),
    }


def _from_sample(data: dict[str, Any]) -> tuple[SParameters, float]:
    sparams = SParameters(
        np.array(data["frequency_hz"]),
        _unpack(data["s"]),
        fixture_from_dict(data["fixture"]),
        data["source"],
        tuple(data["corrections"]),
    )
    return sparams, float(data["thickness_m"])


def _finite(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _number(x: float | None) -> float:
    return float("nan") if x is None else float(x)


def _pack(x: ComplexArray) -> dict[str, Any]:
    """Split a complex array into two nested lists, with null for anything not finite."""

    def clean(part: FloatArray) -> Any:
        out = part.astype(object)
        out[~np.isfinite(part)] = None
        return out.tolist()

    return {"re": clean(x.real), "im": clean(x.imag)}


def _unpack(data: dict[str, Any]) -> ComplexArray:
    re, im = (np.array(data[k], dtype=np.float64) for k in ("re", "im"))
    return np.asarray(re + 1j * im, dtype=np.complex128)


def mask(where: Sequence[Any] | np.ndarray[Any, Any]) -> tuple[bool, ...]:
    """Plain booleans for ``Finding.where``."""
    return tuple(bool(x) for x in where)
