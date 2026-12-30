# Changelog

## 0.1.0 (2026-12-29)

First version.

- Permittivity and permeability of a slab from two-port S-parameters in a TEM cell, a rectangular
  waveguide, or free space at an angle. Every phase branch is returned, and one is chosen only when
  the data allow it.
- Retrieval with permeability one, which also works where the slab is half a wave thick.
- A fit of one material over the band, together with misplaced reference planes and a reversed
  reflection sign. Debye, Drude, Lorentz and split-ring terms.
- Standard deviations from noise, thickness and plane errors.
- A verdict per frequency, with findings that say what is wrong and what to do. Among them: gain, a
  reversed reflection sign, half-wave thickness, and values below one that no passive material has,
  the usual sign of a wrong thickness.
- Figures for the material, the S-parameters, the branches, the findings and the fit, and a
  self-contained interactive HTML report.
- Touchstone files, a JSON result, and the command `metaretrieval`.
- Exports to EdgeCEM and radiantarray, which refuse what a dielectric layer cannot hold. Materials
  for EdgeFEM regions, and its sweeps as input.
