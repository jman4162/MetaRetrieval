# Field-solver runs behind the stored curves

The curves in `tests/data/fullwave` come from these scripts. The tests and
`benchmarks/validation.py` read the curves, so neither needs a solver.

| Script | Solver | Writes |
|---|---|---|
| `edgefem_slabs.py` | EdgeFEM from `main`, with [#28](https://github.com/jman4162/EdgeFEM/pull/28) | seven slabs, 1 mm mesh |
| `edgefem_loop.py` | the same | loop and wire cell |
| `openems_loop.py` | openEMS 0.37.0rc1 (27dcde1c2) | loop and wire cell, one or two cells deep |

The loop cell is the capacitively loaded loop of J. A. Hodge, M.S. thesis,
Virginia Tech, 2014, figures 2.1 and 2.36 to 2.38: a 5 × 2.5 mm copper loop with
0.5 mm traces and two stubs, on one face of a 1.3 mm FR4 slab, and a 0.5 mm wire
on the other. The box is 5.4 mm wide, read from the scale of figure 2.37; the
text does not state it. Metal is a perfect conductor without thickness in both
models. The loss of the FR4 is a loss tangent of 0.02 in EdgeFEM, and in openEMS
a conductivity that equals it at 6 GHz.

An EdgeFEM solve with 130,000 elements takes 7 GB of memory, so
`edgefem_loop.py` runs two at a time.

## Mesh study

Frequency of least transmission of the loop with the continuous wire
(`tests/data/fullwave/mesh-study.json`). EdgeFEM first:

| Element at metal edges | Growth per mm | Tetrahedra | Dip |
|---|---|---|---|
| 0.12 mm | 0.35 | 18,046 | 5.767 GHz |
| 0.03 mm | 0.6 | 47,816 | 5.955 GHz |
| 0.015 mm | 0.6 | 94,576 | 6.026 GHz |
| 0.008 mm | 0.6 | 172,013 | 6.059 GHz |
| 0.06 mm | 0.5 | 28,236 | 5.923 GHz |
| 0.06 mm | 0.35 | 47,366 | 5.970 GHz |
| 0.06 mm | 0.25 | 65,248 | 6.027 GHz |
| 0.03 mm | 0.4 | 82,157 | 6.059 GHz |
| 0.02 mm | 0.4 | 130,350 | 6.093 GHz |

The largest element is 0.5 to 0.7 mm. The dip rises with every refinement.
Halving the growth at 0.06 mm moves it by 0.10 GHz, as much as going from 0.03 to
0.008 mm at the edges does with a growth of 0.6.

openEMS:

| Step at metal edges | Cells | Dip |
|---|---|---|
| 0.2 mm | 27,255 | 6.171 GHz |
| 0.1 mm | 67,797 | 6.202 GHz |
| 0.05 mm | 259,290 | 6.237 GHz |
| 0.035 mm | 529,724 | 6.224 GHz |

The stored curves use 0.02 mm and 0.4 per mm in EdgeFEM, and 0.05 mm in openEMS.
