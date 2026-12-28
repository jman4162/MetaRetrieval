# Tutorial: a measured plate with two hidden errors

A 3 mm plate of PTFE was measured in a WR-187 waveguide. PTFE has a permittivity of 2.0 to 2.1 and is
not magnetic, so the right answer is known. The file comes from a
[public data set](https://doi.org/10.5281/zenodo.15357037) (CC BY 4.0). `examples/ptfe.py` runs
the three steps. The last section is about a unit cell instead of a plate.

## 1. Retrieve what was recorded

```python
import metaretrieval as mr

guide = mr.RectangularWaveguide.standard("WR-187")
s = mr.read_touchstone("tests/data/ptfe/wr187.s2p", guide)
raw = mr.retrieve(s, 3e-3)
```

The medians are ε′ = 0.73 and μ′ = 2.77. The numbers reproduce the data, and they are wrong. The
verdict is `UNDERDETERMINED`, with one finding:

> REFLECTION_SIGN: With the sign of S11 and S22 reversed, this is a nonmagnetic slab of permittivity
> 2.05-0.0042j. If the sample is not magnetic, apply negate_reflection(). If a short circuit is known
> to read -1, pass reflection_sign_verified=True.

![Retrieved as recorded, hatched over the whole band](figures/ptfe-raw.png)

Instruments and post-processing differ in the sign of S11. A slab with ε and μ exchanged gives the
same data with the opposite sign, so one measurement cannot tell a dielectric from a magnetic
material. You have to know which one you have, or how a short circuit reads.

## 2. Fit one material and the errors of the setup

```python
fitted = mr.fit(s, 3e-3)
```

`fit` looks for one permittivity over the band, the distance from each reference plane to the plate,
and the sign. It finds ε = 2.059 − 0.017j, planes off by −0.065 and −0.020 mm, and a reversed sign.
The rms misfit is 0.006, against 0.051 with the sign as recorded.

![Data, fitted slab and misfit](figures/ptfe-fit.png)

## 3. Correct, and retrieve again

```python
fixed = mr.retrieve(fitted.corrected(), 3e-3, noise=0.003)
fixed.report("ptfe.html")
```

The medians are now ε′ = 2.059 and μ′ = 1.005, and the verdict is `LOCAL_MODEL_SUPPORTED`. The fit
assumed μ = 1. This retrieval did not, so μ′ within 0.03 of 1 across the band is a check on it. The
result lists both corrections, and so does every file written from it.

![Material, branches and findings after the corrections](figures/ptfe-summary.png)

## The same from a shell

```bash
metaretrieval retrieve wr187.s2p -d 3mm -x WR-187                # exit status 1, sign in doubt
metaretrieval fit wr187.s2p -d 3mm -x WR-187 --corrected fixed.s2p
metaretrieval retrieve fixed.s2p -d 3mm -x WR-187 --noise 0.003 --report ptfe.html --layer ptfe.json
```

## A structured cell

For a unit cell the question is different: does the slab have an ε and μ at all? This cell is a
capacitively loaded loop on one face of an FR4 slab and a wire on the other, with a period of 5.4 mm.

```python
one = mr.read_touchstone("one-cell.s2p", mr.TEM())
two = mr.read_touchstone("two-cells.s2p", mr.TEM())

mr.retrieve(one, 5.4e-3, period=5.4e-3).verdict  # AMBIGUOUS_BRANCH
result = mr.retrieve(one, 5.4e-3, period=5.4e-3, second=(two, 10.8e-3), max_index=5)
```

One cell leaves the branch open, and a slab twice as thick cannot close it: every branch of the first
fits one of the second. Here a bound of 5 on the index decides. The second slab answers the other
question. Below 5 GHz both thicknesses give the same values. Around the resonance they do not, and
the verdict there is `EFFECTIVE_SLAB_ONLY`.

![Permittivity and permeability of the loop cell from two solvers](figures/loop.png)

ε′ and μ′ are both negative from about 6.3 to 6.7 GHz in all three curves. The negative ε″ next to
the resonance looks like gain. The cell has none: it comes from describing a structured cell by a
uniform slab, and the finding `GAIN` marks it. The figure comes from `examples/loop.py`, and
[the validation page](validation.md) has the comparison of the two solvers.
