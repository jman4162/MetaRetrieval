# MetaRetrieval

Effective permittivity and permeability of a slab from its S-parameters, measured or simulated.

One slab does not have one answer. Its phase is known only up to whole turns, so several pairs of
ε and μ reproduce the same data. Most retrieval scripts return one of them. MetaRetrieval returns
all of them, chooses one only when the data allow it, and says how far the numbers can be trusted.

![Retrieval from PTFE measured in WR-187](docs/figures/ptfe-summary.png)

## Install

```bash
pip install git+https://github.com/jman4162/MetaRetrieval
```

Python 3.11 or later, with NumPy, SciPy and Matplotlib.

## Use

```python
import metaretrieval as mr

s = mr.read_touchstone("sample.s2p", mr.RectangularWaveguide.standard("WR-187"))
result = mr.retrieve(s, 3e-3, noise=0.003)  # thickness in metres

result.verdict  # LOCAL_MODEL_SUPPORTED, AMBIGUOUS_BRANCH, ...
result.findings  # what is wrong, where in the band, and what to do about it
result.epsilon  # complex, one value per frequency; an error if the branch is ambiguous
result.epsilon_std  # from the noise, thickness and plane errors you state
result.candidates  # every branch

result.plot("summary").savefig("summary.png")
result.report("report.html")  # one file: hover, table, light and dark
result.save("result.json")
```

The same from a shell. The exit status is 1 when the verdict says not to use the numbers.

```bash
metaretrieval retrieve sample.s2p -d 3mm -x WR-187 --report report.html
metaretrieval fit sample.s2p -d 3mm -x WR-187 --corrected fixed.s2p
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

Nothing is corrected silently. A reversed sign, a shifted plane or a conjugated file is reported,
and corrected only when you ask.

## How well it works

[docs/validation.md](docs/validation.md) lists every check with its bar, including the ones that
miss. A script writes that page.

## Limits

- Isotropic samples only. An anisotropic one gives a number that holds for that angle and polarization.
- One thickness often cannot settle the branch of a thick or strongly dispersive sample. Measure a
  second thickness, not in a simple ratio to the first, and pass it as `second=`.
- The branch test can choose wrongly for a magnetic material that absorbs strongly outside the band
  in both ε and μ.

## With other packages

Results go to [EdgeCEM](https://pypi.org/project/edgecem/) and
[radiantarray](https://pypi.org/project/radiantarray/) as dielectric layers, and to
[EdgeFEM](https://github.com/jman4162/EdgeFEM) as region materials. An export is refused when the
target cannot hold the result, for example a permeability other than 1. See
[docs/integration.md](docs/integration.md).

## More

[Method and conventions](docs/theory.md) ·
[Tutorial: a measured plate with two hidden errors](docs/tutorial.md) ·
[Changelog](CHANGELOG.md)

Apache-2.0. The PTFE files in `tests/data/ptfe` are CC BY 4.0; see the README there.
