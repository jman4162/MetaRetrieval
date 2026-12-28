"""Colors, line styles and sizes shared by every figure and the HTML report."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from metaretrieval.result import Verdict

if TYPE_CHECKING:
    from matplotlib.figure import Figure

Size = Literal["screen", "ieee", "ieee_double", "nature", "poster"]

# Width in inches, height of one row of panels in inches, base font size in points.
SIZES: dict[str, tuple[float, float, float]] = {
    "screen": (9.0, 2.6, 10.0),
    "ieee": (3.5, 1.45, 6.5),
    "ieee_double": (7.0, 2.0, 8.0),
    "nature": (3.5, 1.45, 6.0),
    "poster": (12.0, 4.0, 17.0),
}

INK = ("#191919", "#efefef")
MUTED = ("#666666", "#9c9c9c")
GRID = ("#e7e7e7", "#333333")
SURFACE = ("#ffffff", "#191919")
CONTEXT = ("#b4b4b4", "#5c5c5c")

# Light and dark steps in fixed order: neighbours stay apart for color-blind readers.
CATEGORICAL = (
    ("#257de0", "#338ced"),
    ("#f47230", "#e76624"),
    ("#00b894", "#00a888"),
    ("#f2a600", "#d28e05"),
    ("#ee7fac", "#e24d8b"),
    ("#008a17", "#0aac23"),
    ("#6a4ce2", "#9887ef"),
    ("#ec4647", "#eb6263"),
)


@dataclass(frozen=True)
class Look:
    """How one role is drawn. ``dash`` is an on-off pattern in points, empty for solid."""

    color: tuple[str, str]
    width: float = 2.0
    dash: tuple[float, ...] = ()


ROLES: dict[str, Look] = {
    "epsilon": Look(CATEGORICAL[0]),
    "mu": Look(CATEGORICAL[1]),
    "chosen": Look(CATEGORICAL[0], 2.5),
    "port1": Look(CATEGORICAL[0]),
    "port2": Look(CATEGORICAL[1]),
    "model": Look(INK, 1.5, (5, 3)),
    "expected": Look(MUTED, 1.5, (6, 4)),
    "other": Look(CONTEXT, 1.2),
    # Equal candidates get equal weight in one neutral color: none of them is the answer.
    "option0": Look(MUTED, 1.6),
    "option1": Look(MUTED, 1.6, (5, 2)),
    "option2": Look(MUTED, 1.6, (1.5, 2)),
    **{f"source{i}": Look(c) for i, c in enumerate(CATEGORICAL)},
}


@dataclass(frozen=True)
class Mark:
    """Label, icon and color of a verdict. The three always appear together."""

    label: str
    icon: str
    color: str


GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
VERDICTS: dict[Verdict, Mark] = {
    Verdict.LOCAL_MODEL_SUPPORTED: Mark("local model supported", "✓", GOOD),
    Verdict.EFFECTIVE_SLAB_ONLY: Mark("effective slab only", "●", WARNING),
    Verdict.ILL_CONDITIONED: Mark("ill-conditioned", "▲", SERIOUS),
    Verdict.UNDERDETERMINED: Mark("underdetermined", "▲", SERIOUS),
    Verdict.MULTIMODE_OR_NONLOCAL: Mark("cell too large", "▲", SERIOUS),
    Verdict.AMBIGUOUS_BRANCH: Mark("ambiguous branch", "▲", SERIOUS),
    Verdict.INCONSISTENT_DATA: Mark("inconsistent data", "✕", CRITICAL),
    Verdict.INSUFFICIENT_DATA: Mark("insufficient data", "✕", CRITICAL),
}


def rc(size: Size) -> Any:
    """Matplotlib settings for one size preset."""
    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}; known: {', '.join(SIZES)}")
    font = SIZES[size][2]
    return {
        "font.size": font,
        "axes.titlesize": font,
        "axes.titlelocation": "left",
        "axes.labelsize": font,
        "xtick.labelsize": 0.9 * font,
        "ytick.labelsize": 0.9 * font,
        "legend.fontsize": 0.9 * font,
        "figure.titlesize": 1.15 * font,
        "figure.facecolor": SURFACE[0],
        "axes.facecolor": SURFACE[0],
        "axes.edgecolor": CONTEXT[0],
        "axes.labelcolor": MUTED[0],
        "axes.titlecolor": INK[0],
        "text.color": INK[0],
        "xtick.color": CONTEXT[0],
        "ytick.color": CONTEXT[0],
        "xtick.labelcolor": MUTED[0],
        "ytick.labelcolor": MUTED[0],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID[0],
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "hatch.color": CONTEXT[0],
        "hatch.linewidth": 0.6,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }


def save_figure(
    figure: Figure, path: str | Path, formats: tuple[str, ...] = ("pdf", "png")
) -> list[Path]:
    """Write a figure once per format, as ``path`` with each suffix."""
    base = Path(path)
    out = [base.with_name(f"{base.name}.{kind}") for kind in formats]
    for target in out:
        figure.savefig(target, bbox_inches="tight")
    return out
