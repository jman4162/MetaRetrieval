# MetaRetrieval

[![PyPI](https://img.shields.io/pypi/v/metaretrieval)](https://pypi.org/project/metaretrieval/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25776285.svg)](https://doi.org/10.5281/zenodo.25776285)
[![CI](https://github.com/jman4162/MetaRetrieval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jman4162/MetaRetrieval/actions/workflows/ci.yml)
[![Validation](https://img.shields.io/badge/validation-23%20of%2025%20checks%20met-blue)](https://github.com/jman4162/MetaRetrieval/blob/main/docs/validation.md)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fjman4162%2FMetaRetrieval%2Fmain%2Fpyproject.toml)](https://github.com/jman4162/MetaRetrieval/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/jman4162/MetaRetrieval/blob/main/LICENSE)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange)](#limits)

Effective permittivity and permeability of a slab from its S-parameters, measured or simulated, with
every phase branch, error bars, and a verdict on whether to use the numbers.

**A retrieval can reproduce your data and still be wrong.** This is a 3 mm PTFE plate from a
[public data set](https://doi.org/10.5281/zenodo.15357037). PTFE has a permittivity of 2.0 to 2.1 and
is not magnetic.

| WR-187, median over the band | ε′ | μ′ | Verdict |
|---|---|---|---|
| The file as recorded | 0.73 | 2.77 | `UNDERDETERMINED`: the reflection sign may be reversed |
| With the sign and the reference planes corrected | 2.059 | 1.005 | `LOCAL_MODEL_SUPPORTED` |

Both rows reproduce their S-parameters. MetaRetrieval questioned the first, named the likely cause, and
found the corrections behind the second. It applies a correction only when asked.

<img src="https://raw.githubusercontent.com/jman4162/MetaRetrieval/main/docs/figures/ptfe-summary.png" width="760" alt="Permittivity and permeability of the PTFE plate with error bands, the index of every branch, and the findings along the band">

## Why use it

- **You see every answer.** The phase through a slab is known only up to whole turns, so several pairs
  of ε and μ fit the same data. All of them are returned. One is chosen only when the data allow it.
- **It checks the measurement.** Reversed reflection signs, shifted reference planes, conjugated files,
  a wrong thickness and apparent gain are reported, with the part of the band and what to do.
- **You get error bars** from the noise, thickness and plane errors you state.
- **It shows its work.** Figures of the material, the branches and the misfit come with every result,
  and so does a one-file HTML report with hover, tables, and light and dark modes.
- **Its misses are published.** [The validation page](https://github.com/jman4162/MetaRetrieval/blob/main/docs/validation.md)
  is written by a script and lists the checks that fail.

It is written for people who characterize materials in waveguides or free space, and for people who
design metamaterial and metasurface unit cells.

## Install

```bash
pip install metaretrieval
```

Python 3.11 or later, with NumPy, SciPy and Matplotlib.

## Quick start

Download the PTFE file:

```bash
curl -O https://raw.githubusercontent.com/jman4162/MetaRetrieval/main/tests/data/ptfe/wr187.s2p
```

```python
import metaretrieval as mr

s = mr.read_touchstone("wr187.s2p", mr.RectangularWaveguide.standard("WR-187"))

raw = mr.retrieve(s, 3e-3)  # thickness in metres
raw.verdict  # UNDERDETERMINED
raw.findings  # what is wrong, where in the band, and what to do about it

fitted = mr.fit(s, 3e-3)  # one nonmagnetic material, two plane offsets and the sign
result = mr.retrieve(fitted.corrected(), 3e-3, noise=0.003)  # does not assume mu = 1

result.verdict  # LOCAL_MODEL_SUPPORTED
result.epsilon  # complex, one value per frequency; an error if the branch is ambiguous
result.epsilon_std  # from the noise, thickness and plane errors you state
result.candidates  # every branch

result.plot("summary").savefig("summary.png")
result.report("report.html")  # one file: hover, table, light and dark
result.save("result.json")
```

The same from a shell. The exit status is 1 when the verdict says not to use the numbers.

```bash
metaretrieval retrieve wr187.s2p -d 3mm -x WR-187
metaretrieval fit wr187.s2p -d 3mm -x WR-187 --corrected fixed.s2p
metaretrieval retrieve fixed.s2p -d 3mm -x WR-187 --noise 0.003 --report report.html
```

Fields vary as exp(+jωt), so loss is a negative imaginary part. Plots show the loss as ε″ = −Im ε.
`metaretrieval.conventions.from_physics_convention` converts values written the other way.

## What it does

| Function | Finds |
|---|---|
| `retrieve` | ε and μ at each frequency, for every branch |
| `retrieve_nonmagnetic` | ε at each frequency with μ = 1; works where the slab is half a wave thick |
| `fit` | one material for the whole band, together with misplaced reference planes and a reversed reflection sign |
| `fit_dispersion` | Debye, Drude, Lorentz and split-ring terms through retrieved values |
| `Stack` | the forward problem: S-parameters of layers with any ε and μ |

Samples can sit in a TEM cell, in a rectangular waveguide, or in free space at an angle in TE or TM.

| Verdict | Meaning |
|---|---|
| `LOCAL_MODEL_SUPPORTED` | nothing in the data contradicts a homogeneous material |
| `EFFECTIVE_SLAB_ONLY` | the numbers reproduce this slab and may change with its thickness |
| `ILL_CONDITIONED` | small errors in the S-parameters give large errors here |
| `MULTIMODE_OR_NONLOCAL` | the cell is too large for one effective wave |
| `AMBIGUOUS_BRANCH` | more than one branch fits; all are returned and none is chosen |
| `UNDERDETERMINED` | two different explanations fit equally well |
| `INCONSISTENT_DATA` | no symmetric, passive slab gives these S-parameters |
| `INSUFFICIENT_DATA` | there is no usable signal |

## How well it works

23 of 25 checks with a bar are met.

| Checked against | Result |
|---|---|
| 1000 random slabs, closed form | largest relative error 4e-14 |
| EdgeFEM, seven slabs, among them lossy, magnetic and negative ones | ε and μ within 1.1% up to 10 GHz |
| Loop-and-wire unit cell, EdgeFEM and openEMS | resonances 2.3% and 1.9% apart |
| Measured PTFE, four waveguide bands | ε′ from 1.9995 to 2.0733. **Missed:** WR-90 is 0.0005 below the bar of 2.0 |
| Measured polypyrrole composites, a blind test run once | four of five expectations met. **Missed:** ε′ agrees between neighbouring bands in 6 of 12 cases |
| Choice of branch, 10,400 random slabs built to be hard | 6,111 right, 4,217 left open, 71 chosen but rejected by the verdict, 1 wrong |

The PTFE bar was set after looking at the data, so that row is a regression test and not evidence of
accuracy. Every bar and its result are on
[the validation page](https://github.com/jman4162/MetaRetrieval/blob/main/docs/validation.md).

## Limits

- Alpha: the interface may change before 1.0.
- Isotropic samples only. An anisotropic one gives a number that holds for that angle and polarization.
- One thickness often cannot settle the branch of a thick or strongly dispersive sample. Measure a
  second thickness, not in a simple ratio to the first, and pass it as `second=`.
- The branch test can choose wrongly for a magnetic material that absorbs strongly outside the band
  in both ε and μ.
- It does not simulate unit cells. Bring S-parameters from a measurement or from a field solver such
  as [EdgeFEM](https://github.com/jman4162/EdgeFEM).

## With other packages

| Package | What passes between them |
|---|---|
| [EdgeFEM](https://github.com/jman4162/EdgeFEM) | its sweeps come in; ε and μ go out as region materials |
| [EdgeCEM](https://github.com/jman4162/EdgeCEM) | dielectric layers go out, for radomes |
| [radiantarray](https://github.com/jman4162/radiantarray) | dielectric layers go out, for superstrates |

An export is refused when the target cannot hold the result, for example a permeability other than 1.

## Documentation

| Page | Contents |
|---|---|
| [Tutorial](https://github.com/jman4162/MetaRetrieval/blob/main/docs/tutorial.md) | the PTFE plate step by step, then a structured cell |
| [Method and conventions](https://github.com/jman4162/MetaRetrieval/blob/main/docs/theory.md) | equations, the choice of branch, verdicts, references |
| [Validation](https://github.com/jman4162/MetaRetrieval/blob/main/docs/validation.md) | every check, its bar and its result |
| [Integration](https://github.com/jman4162/MetaRetrieval/blob/main/docs/integration.md) | EdgeFEM, EdgeCEM, radiantarray, and JSON output for scripts and agents |
| [Changelog](https://github.com/jman4162/MetaRetrieval/blob/main/CHANGELOG.md) | what changed in each version |

## Citation

If you use MetaRetrieval in academic work, please cite the version you used:

```bibtex
@software{hodge2026metaretrieval,
  author    = {Hodge, John},
  title     = {{MetaRetrieval}: Effective permittivity and permeability from {S}-parameters},
  year      = {2026},
  version   = {0.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25776286},
  url       = {https://github.com/jman4162/MetaRetrieval},
  license   = {Apache-2.0}
}
```

This DOI is for version 0.1.0. [10.5281/zenodo.25776285](https://doi.org/10.5281/zenodo.25776285)
always leads to the latest version, and lists the DOI of each one.

BibTeX styles that do not know `@software` treat it as `@misc`. Please also cite the method you rely
on; the papers are listed under
[references](https://github.com/jman4162/MetaRetrieval/blob/main/docs/theory.md#references).

## License

[Apache-2.0](https://github.com/jman4162/MetaRetrieval/blob/main/LICENSE). The PTFE files in
`tests/data/ptfe` are CC BY 4.0; see
[the note there](https://github.com/jman4162/MetaRetrieval/blob/main/tests/data/ptfe/README.md).
Questions and bug reports are welcome in
[the issues](https://github.com/jman4162/MetaRetrieval/issues).
