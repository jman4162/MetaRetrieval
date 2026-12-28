# Method and conventions

## Conventions

- Fields vary as exp(+jωt). A passive material has Im ε ≤ 0 and Im μ ≤ 0. A delay is a negative angle.
- SI units: hertz, metres. Angles are in radians inside the package.
- S-parameters refer to the two faces of the slab and are normalized to the air-filled fixture.
  `shift_planes` moves the planes. The reference impedance written in a Touchstone file is ignored.
- A short circuit reads S11 = −1.

## One slab

With the symmetric response r = (S11 + S22)/2 and t = (S21 + S12)/2, the slab has a wave impedance z,
relative to the fixture, and a phase factor p = exp(−γd):

    z² = ((1 + r)² − t²) / ((1 − r)² − t²)
    p  = t / (1 − r (z − 1)/(z + 1))

This is the Nicolson-Ross-Weir inversion in the form of Smith et al. The sign of z is the one that
makes the slab passive. The fixture supplies the transverse wavenumber k_t and the impedance of
air, and γ² = k_t² − εμk₀² with z then gives ε and μ, for TE and TM alike.

The inversion fails where the slab is half a wave thick, because r vanishes and z with it.
`retrieve` marks those points `HALF_WAVE`. `retrieve_nonmagnetic` assumes μ = 1 and fits ε at each
frequency to all four S-parameters, which stays well conditioned there.

## Branches

The logarithm of p leaves γd open by 2πjm. Each integer m is a branch with its own ε(f) and μ(f), and
each reproduces the data exactly. One extra turn adds c/(fd) to the index.

Two facts separate the branches. The real part of ε, and of μ, follows from its loss by the
Kramers-Kronig relation. Loss outside the band is not measured, but in a passive material it can add
only a constant and a term that rises with frequency. A turn too many adds a term that falls, about
as 1/f. So a branch with too many turns contradicts causality, and one with too few imitates a
material that absorbs outside the band in both quantities.

`retrieve` applies two tests:

1. **Permeability.** It is one across the band, as far as the noise can tell.
2. **Dispersion.** Neither quantity falls, at least one needs no absorption outside the band, and
   neither shows gain.

The one branch with μ = 1 is chosen if its dispersion fits too, or if the band is wide enough that no
other branch could imitate it. Otherwise a branch is chosen only if it alone passes a test, every
other branch misses the dispersion test by half a turn, and the band spans a ratio of at least 1.28.
In every other case the verdict is `AMBIGUOUS_BRANCH`, and `result.epsilon` raises an error that says
so. `result.select(m)` overrides the choice and is recorded in the saved file.

Four things help: a wider band, a thinner sample, a second thickness (`second=`, `--second`), and a
bound on the index (`max_index`, 10 unless you set it).

A second thickness settles little if the two are in a ratio of small whole numbers. If it is q/p times
the first, every p-th branch of the first fits it too: all of them for a sample twice as thick, every
third for 30 and 50 mm. For a thin sample those branches lie beyond `max_index`; for a thick one,
choose a ratio like 20 to 27. A structured sample comes in whole cells, so a second thickness can test
whether its values belong to a material, but not settle the branch of a single cell.

## Uncertainty

`noise`, `thickness_std` and `plane_std` are standard deviations. They are propagated to first order
through the inversion, separately for the real and imaginary parts. The result is an error bar for
the branch, not for the choice of branch.

## Verdicts

Each finding covers a part of the band and carries a verdict. At each frequency the worst one holds.
The verdict of the result is the worst one that covers at least a tenth of the band.

A structured sample, one with `period=`, needs a second thickness before it can be
`LOCAL_MODEL_SUPPORTED`: a single layer of cells has effective parameters that depend on its
surfaces.

### A wrong thickness

At normal incidence S fixes only the products ε d and μ d. A thickness entered twice too large halves
both values and fits the data exactly. The finding `NOT_CAUSAL` catches this if a value ends up below
one. Loss at a frequency g, outside the band, adds

    c g / (g² − f²),  c ≥ 0

to ε′, and f² times this rises with f on both sides of g. So once the loss inside the band is taken
out, f² (ε′ − 1) of a passive material cannot fall. ε′ may lie below one while it rises, as for a
plasma. A constant 0.5 is impossible.

The check covers μ too, unless `period=` is given: currents in metal inclusions can hold the effective
permeability of a structure below one.

Data recorded with exp(−iωt) are caught the same way: read as exp(+jωt), they give −ε* and −μ*, both
negative and constant. The message then points to `conjugate()`.

Two errors stay hidden. A thickness entered too small raises both values, and nothing forbids that. A
magnetic sample with μ′ = 2 may be entered twice too thick before μ′ reaches one. For a sample known
not to be magnetic, look at μ′: it should be one.

## Fit

`fit` looks for one material over the whole band: a constant, or a constant with Debye, Drude,
Lorentz or split-ring terms. It also fits the distance from each reference plane to the sample and
tries both signs of the reflection. `corrected()` returns the data with those errors removed and a
note of each. `retrieve` on the corrected data is then an independent look at the material, since
the fit used one number per quantity and the retrieval has one per frequency.

## References

- A. M. Nicolson and G. F. Ross, *IEEE Trans. Instrum. Meas.* 19, 377 (1970).
- W. B. Weir, *Proc. IEEE* 62, 33 (1974).
- D. R. Smith, S. Schultz, P. Markoš and C. M. Soukoulis, *Phys. Rev. B* 65, 195104 (2002).
- X. Chen, T. M. Grzegorczyk, B.-I. Wu, J. Pacheco and J. A. Kong, *Phys. Rev. E* 70, 016608 (2004).
- J. Baker-Jarvis, E. J. Vanzura and W. A. Kissick, *IEEE Trans. Microw. Theory Tech.* 38, 1096 (1990).
- Z. Szabó, G.-H. Park, R. Hedge and E.-P. Li, *IEEE Trans. Microw. Theory Tech.* 58, 2646 (2010).
