"""Solve the loop and wire cell with openEMS: openems_loop.py continuous|cut cells out.json.

In the Docker image of antenna-cad, from this folder:

    docker run --rm -v "$PWD:/w" -w /w --entrypoint /opt/openEMS/venv/bin/python \\
        antenna-cad-openems openems_loop.py continuous 1 loop-continuous-openems.json
"""

import json
import sys
import tempfile
from pathlib import Path

import loop_geometry as cell
import numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS

C0, E0 = 299792458.0, 8.8541878128e-12
STEP = 0.05  # mm, at metal edges
PROBE, SOURCE = 4.0, 8.0  # mm from the slab
LOSS_AT = 6e9  # where the conductivity gives the loss tangent
FREQUENCY = np.linspace(3e9, 9e9, 121)
THREADS = 5


def third(edges):
    """One grid line a third of a step inside the metal, one two thirds outside."""
    return [p + side * STEP * k for p, side in edges for k in (1 / 3, -2 / 3)]


def spread(lines, end):
    """Sorted lines from 0 to ``end`` without any that crowd each other."""
    kept = [0.0]
    for x in [*sorted(lines), end]:
        if x - kept[-1] >= 0.45 * STEP:
            kept.append(x)
        elif x == end:
            kept[-1] = end
    return kept


def main(wire, cells, out):
    """Build, run and store S-parameters at the faces of the slab."""
    out = Path(out).resolve()  # openEMS changes the working directory
    depth, face = cell.DEPTH * cells, cell.SLAB / 2
    middles = [cell.DEPTH * (i - (cells - 1) / 2) for i in range(cells)]
    fdtd = openEMS(NrTS=2_000_000, EndCriteria=1e-5)
    fdtd.SetGaussExcite(7.5e9, 6e9)
    fdtd.SetBoundaryCond(["PEC", "PEC", "PMC", "PMC", "PML_8", "PML_8"])
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(1e-3)

    kappa = 2 * np.pi * LOSS_AT * E0 * cell.EPS_R * cell.TAN_D
    slab = csx.AddMaterial("slab", epsilon=cell.EPS_R, kappa=kappa)
    slab.AddBox([0, -face, -depth / 2], [cell.HEIGHT, face, depth / 2], priority=1)
    metal = csx.AddMetal("metal")
    for y, sheets in ((-face, cell.loop()), (face, cell.wire(wire))):
        for x0, z0, x1, z1 in sheets:
            for z in middles:
                metal.AddBox([x0, y, z0 + z], [x1, y, z1 + z], priority=10)

    low, high, trace = cell.LOW, cell.HIGH, cell.TRACE
    x = [(low, 1), (low + trace, -1), (high - 2 * trace, -1), (high - trace, 1), (high, -1)]
    if wire == "cut":
        x += [(cell.CUT, 1), (cell.HEIGHT - cell.CUT, -1)]
    half, gap = cell.HALF, cell.GAP / 2
    z = third([(gap, 1), (gap + trace, -1), (half - trace, 1), (half, -1), (trace / 2, -1)])
    grid.AddLine("x", spread(third(x), cell.HEIGHT))
    grid.AddLine("z", sorted([m + s * v for m in middles for v in z for s in (-1, 1)]))
    grid.AddLine("z", [-depth / 2, depth / 2])
    # openEMS puts a magnetic wall half a cell inside the last grid line.
    wall, coarse = face + cell.SIDE, min(0.35, 4 * STEP)
    for side in (-1, 1):
        grid.AddLine("y", [side * (wall - coarse / 2), side * (wall + coarse / 2)])
        grid.AddLine("y", [side * (face - STEP), side * face, side * (face + STEP)])
    grid.SmoothMeshLines("x", 1.5 * STEP, 1.4)
    grid.SmoothMeshLines("z", 1.5 * STEP, 1.4)
    source, probe = depth / 2 + SOURCE, depth / 2 + PROBE
    for side in (-1, 1):
        grid.AddLine("z", [side * (source + 3), side * source, side * probe])
    grid.SmoothMeshLines("z", 0.6, 1.4)
    grid.SmoothMeshLines("y", coarse, 1.4)

    ports = [
        fdtd.AddWaveGuidePort(
            i + 1,
            [0, -wall, side * source],
            [cell.HEIGHT, wall, side * probe],
            "z",
            ["1", "0", "0"],
            ["0", "1", "0"],
            0,
            excite=1 - i,
        )
        for i, side in enumerate((-1, 1))
    ]
    size = [len(grid.GetLines(axis)) for axis in "xyz"]
    with tempfile.TemporaryDirectory() as folder:
        fdtd.Run(folder, cleanup=False, numThreads=THREADS, verbose=0)
        for port in ports:
            port.CalcPort(folder, FREQUENCY)
    shift = np.exp(2j * 2 * np.pi * FREQUENCY / C0 * PROBE * 1e-3)
    s11 = ports[0].uf_ref / ports[0].uf_inc * shift
    s21 = ports[1].uf_ref / ports[0].uf_inc * shift
    s = np.round(np.array([[s11, s21], [s21, s11]]).transpose(2, 0, 1), 7)  # the cell is symmetric
    data = {
        "solver": "openEMS 0.37.0rc1.post1.dev8+g27dcde1c2",
        "mesh": f"{size[0]} x {size[1]} x {size[2]} cells, {STEP} mm at metal edges",
        "frequency_ghz": np.round(FREQUENCY / 1e9, 6).tolist(),
        "s": {"re": s.real.tolist(), "im": s.imag.tolist()},
    }
    out.write_text(json.dumps(data) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
