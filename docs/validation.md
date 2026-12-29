# Validation

`benchmarks/validation.py` writes this page. 23 of 25 checks with a bar are met. Missed:

- PTFE, WR-90
- Polypyrrole: eps' agrees within 5 % between bands

Each bar was set before its run, except where noted.

## Against closed forms and other codes

| Check | Bar | Result | Met |
|---|---|---|---|
| 1000 random 1 mm slabs, negative values included, in four fixtures | relative error ≤ 1e-8 | largest 4e-14 | yes |
| Forward model against EdgeCEM, four layers, 0 to 80°, TE and TM | \|ΔS\| ≤ 1e-10 | largest 3e-15 | yes |
| Uncertainty against 4,000 noisy copies of one slab | within 10 % | within 2.1% | yes |
| Choice of branch over 10,400 random slabs in 13 kinds | none (a rule, not a bar, is enforced: never one silent answer) | 6,111 right, 4,217 left open, 71 chosen but rejected by the verdict, 1 wrong of 6,183 answers | no bar |

"Left open" means `AMBIGUOUS_BRANCH`: every branch is returned and none is chosen. The random slabs
are harder than most samples. They are 1 to 60 mm thick in bands around 10 GHz, some have resonances
inside or just outside the band, and some are magnetic, noisy, layered or measured from shifted
planes.
`python benchmarks/branches.py 10400` prints the count for each kind.

## Measured: PTFE

3 mm plates in five waveguides, from a public data set
([doi:10.5281/zenodo.15357037](https://doi.org/10.5281/zenodo.15357037), CC BY 4.0). The reflection
is recorded with the opposite sign from the usual one, which `retrieve` and `fit` report.

| Check | Bar | Result | Met |
|---|---|---|---|
| PTFE, WR-284 | ε′ from 2.0 to 2.1, \|μ′ − 1\| ≤ 0.05, reversed sign found | ε′ 2.0733, μ′ 0.997, sign found | yes |
| PTFE, WR-187 | ε′ from 2.0 to 2.1, \|μ′ − 1\| ≤ 0.05, reversed sign found | ε′ 2.0591, μ′ 1.005, sign found | yes |
| PTFE, WR-137 | ε′ from 2.0 to 2.1, \|μ′ − 1\| ≤ 0.05, reversed sign found | ε′ 2.0008, μ′ 1.006, sign found | yes |
| PTFE, WR-90 | ε′ from 2.0 to 2.1, \|μ′ − 1\| ≤ 0.05, reversed sign found | ε′ 1.9995, μ′ 1.007, sign found | **no** |
| PTFE, WR-62, a file no slab explains | `INCONSISTENT_DATA` | `INCONSISTENT_DATA`, rms misfit 0.26 | yes |

This bar was set after looking at the data, so the table is a regression test and not evidence of
accuracy. WR-90 misses the lower end by 0.0005. The bar stays where it was.

## Measured: polypyrrole, a blind test

The same record holds four polymer composites with polypyrrole, 2 mm thick, in the same five
waveguides. `benchmarks/heldout.py` and its expectations were committed as `6f18779` before any
number in that archive was read. It was run once.

| Check | Bar | Result | Met |
|---|---|---|---|
| Polypyrrole: sign found reversed | all 16 | 16 of 16 | yes |
| Polypyrrole: mu' within 0.05 of 1 | all 16 | 16 of 16 | yes |
| Polypyrrole: eps' agrees within 5 % between bands | all 12 | 6 of 12 | **no** |
| Polypyrrole: empty holder within 0.02 of 1 | all 3 | 3 of 3 | yes |
| Polypyrrole: WR-62 called inconsistent | all 4 | 4 of 4 | yes |

The missed expectation assumed that the samples for two neighbouring waveguides are the same
material. The permittivity jumps by up to 21 % where the bands meet, in both directions, and most
for the higher fillings, while the permeability stays within 0.02 of 1. Separate pieces with
different amounts of filler would do that. An error of the retrieval that changes ε by 20 % and
leaves μ at 1 is harder to construct, but these data cannot rule it out.

## Field solvers

`tests/data/fullwave` holds the curves and `examples/fullwave` the scripts that made them.

| Check | Bar | Result | Met |
|---|---|---|---|
| EdgeFEM slab, ε = 4, μ = 1, up to 10 GHz | ε and μ within 2 % | within 1.0% | yes |
| EdgeFEM slab, ε = 4-0.4j, μ = 1, up to 10 GHz | ε and μ within 2 % | within 1.0% | yes |
| EdgeFEM slab, ε = 1, μ = 4, up to 10 GHz | ε and μ within 2 % | within 0.7% | yes |
| EdgeFEM slab, ε = 2, μ = 2, up to 10 GHz | ε and μ within 2 % | within 0.8% | yes |
| EdgeFEM slab, ε = 3-0.3j, μ = 1.5-0.15j, up to 10 GHz | ε and μ within 2 % | within 1.0% | yes |
| EdgeFEM slab, ε = -2-0.1j, μ = 1, up to 10 GHz | ε and μ within 2 % | within 1.1% | yes |
| EdgeFEM slab, ε = -2-0.1j, μ = -1.5-0.1j, up to 10 GHz | ε and μ within 2 % | within 0.3% | yes |
| Loop with continuous wire: frequency of the dip in S21 | EdgeFEM and openEMS within 3 % | 6.09 and 6.24 GHz, 2.3% apart | yes |
| Loop with continuous wire: against the thesis (HFSS, 6.3 GHz read from its text) | none | EdgeFEM -3.3%, openEMS -1.0% | no bar |
| Loop with cut wire: frequency of the dip in S21 | EdgeFEM and openEMS within 3 % | 6.52 and 6.65 GHz, 1.9% apart | yes |
| Loop with cut wire: against the thesis (HFSS, 6.9 GHz read from its text) | none | EdgeFEM -5.5%, openEMS -3.7% | no bar |
| Artificial dielectric, 0.4 mm gaps, 1 mm between sheets | ε within 3 % of radiantarray's 3.467 | within 0.4% | yes |
| Artificial dielectric, 1 mm gaps, 1 mm between sheets | ε within 3 % of radiantarray's 1.890 | within 0.1% | yes |
| Artificial dielectric, 0.4 mm gaps, 0.5 mm between sheets | ε within 3 % of radiantarray's 4.661 | within 0.1% | yes |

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
