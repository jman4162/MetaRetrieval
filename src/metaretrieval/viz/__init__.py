"""Figures and the HTML report.

``result.plot(kind)`` and ``result.report(path)`` call this module. Matplotlib is imported on
the first plot, not with the package.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from matplotlib.figure import Figure

from metaretrieval.result import RetrievalResult
from metaretrieval.viz.figures import (
    compare,
    plot_branches,
    plot_dispersion,
    plot_fit,
    plot_material,
    plot_sparams,
    plot_summary,
    plot_verdict,
)
from metaretrieval.viz.report import render, write_report
from metaretrieval.viz.style import SIZES, save_figure

KINDS: dict[str, Callable[..., Figure]] = {
    "material": plot_material,
    "sparams": plot_sparams,
    "branches": plot_branches,
    "verdict": plot_verdict,
    "summary": plot_summary,
}


def plot(result: RetrievalResult, kind: str = "material", **options: Any) -> Figure:
    """Draw one of ``KINDS``."""
    if kind not in KINDS:
        raise ValueError(f"unknown plot {kind!r}; known: {', '.join(KINDS)}")
    return KINDS[kind](result, **options)


__all__ = [
    "KINDS",
    "SIZES",
    "compare",
    "plot",
    "plot_branches",
    "plot_dispersion",
    "plot_fit",
    "plot_material",
    "plot_sparams",
    "plot_summary",
    "plot_verdict",
    "render",
    "save_figure",
    "write_report",
]
