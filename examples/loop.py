"""Material of the thesis loop and wire cell from two field solvers: writes docs/figures/loop.png."""

import sys
from pathlib import Path

import metaretrieval as mr
from metaretrieval import viz

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from fullwave import cell

CELL = 5.4e-3

SOURCES = {
    "EdgeFEM, one cell": ("edgefem", 1),
    "openEMS, one cell": ("openems", 1),
    "openEMS, two cells": ("openems", 2),
}


def main():
    """Retrieve each curve on the first branch and draw them together."""
    results = {}
    for name, (solver, count) in SOURCES.items():
        s = cell(solver, "continuous", count).select(4e9, 9e9)
        results[name] = mr.retrieve(s, count * CELL, period=CELL, max_index=5 if count == 1 else 2)
        print(name, results[name].verdict, results[name].branch_reason)
    figure = viz.compare(results, title="Loop with continuous wire")
    figure.savefig(ROOT / "docs" / "figures" / "loop.png", dpi=130)


if __name__ == "__main__":
    main()
