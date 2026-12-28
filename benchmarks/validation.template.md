# Validation

`benchmarks/validation.py` writes this page. {{COUNT}} checks with a bar are met. Missed:

{{MISSED}}

Each bar was set before its run, except where noted.

## Against closed forms and other codes

{{EXACT}}

"Left open" means `AMBIGUOUS_BRANCH`: every branch is returned and none is chosen. The random slabs
are harder than most samples. They are 1 to 60 mm thick in bands around 10 GHz, some have resonances
inside or just outside the band, and some are magnetic, noisy, layered or measured from shifted
planes.
`python benchmarks/branches.py 10400` prints the count for each kind.

## Measured: PTFE

3 mm plates in five waveguides, from a public data set
([doi:10.5281/zenodo.15357037](https://doi.org/10.5281/zenodo.15357037), CC BY 4.0). The reflection
is recorded with the opposite sign from the usual one, which `retrieve` and `fit` report.

{{PTFE}}

This bar was set after looking at the data, so the table is a regression test and not evidence of
accuracy. WR-90 misses the lower end by 0.0005. The bar stays where it was.

## Measured: polypyrrole, a blind test

The same record holds four polymer composites with polypyrrole, 2 mm thick, in the same five
waveguides. `benchmarks/heldout.py` and its expectations were committed as `6f18779` before any
number in that archive was read. It was run once.

{{BLIND}}

The missed expectation assumed that the samples for two neighbouring waveguides are the same
material. The permittivity jumps by up to 21 % where the bands meet, in both directions, and most
for the higher fillings, while the permeability stays within 0.02 of 1. Separate pieces with
different amounts of filler would do that. An error of the retrieval that changes ε by 20 % and
leaves μ at 1 is harder to construct, but these data cannot rule it out.

## Field solvers

`tests/data/fullwave` holds the curves and `examples/fullwave` the scripts that made them.

{{SOLVED}}

The loop is the cell of the 2014 thesis described in `examples/fullwave/README.md`. Neither solver
has fully converged: the dip of EdgeFEM still rises as its mesh is refined, by 0.10 GHz when the
elements grow half as fast away from the metal, and that of openEMS is at 6.17, 6.20, 6.24 and
6.22 GHz on four grids. The mesh study is in `examples/fullwave/README.md`.

In the openEMS curve the retrieved permittivity is negative up to 6.8 GHz and the permeability from
6.3 to 7.2 GHz, on the branch without extra turns. The thesis reports a negative index in a band
around 6.3 GHz without giving its edges. One cell does not fix the branch, and `retrieve` says so; the branch follows from a bound
on the index (`max_index=5`).

A slab of two cells gives the same ε and μ within 4 % from 3 to 5 GHz. From 5.3 to 7.35 GHz the
values for one and two cells are more than 5 % apart, and up to 86 %. Both are negative from 6.3 to
6.75 GHz with either thickness, but the numbers there describe one slab and not a material. The
verdict is `EFFECTIVE_SLAB_ONLY`.
