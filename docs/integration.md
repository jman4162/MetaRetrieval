# With other packages

## Dielectric layers: EdgeCEM and radiantarray

```python
from metaretrieval.interop import as_dielectric, edgecem, radiantarray

wall = edgecem.layer(result)  # edgecem.layers.Layer
superstrate = radiantarray.layer(result)  # radiantarray.stack.Layer
as_dielectric(result).save("layer.json")  # for anything else
```

These packages hold a layer as one permittivity ≥ 1 and one loss tangent. The export takes the median
over the band and raises `ExportRefused` when that would misstate the result:

| Problem | Meaning | Can be forced |
|---|---|---|
| `verdict` | part of the band is not `LOCAL_MODEL_SUPPORTED` | yes; a narrower `band=` may do |
| `mu` | the permeability is not 1, or has loss | yes |
| `dispersion` | ε changes across the band | yes; a narrower `band=` may do |
| `uncertain` | the error bars are too wide | yes |
| `gain` | the median loss is negative | yes; the export uses zero loss |
| `anisotropy` | the sample is structured and was seen along one axis only | yes |
| `eps` | ε is below 1 | no |
| branch | no branch is chosen | no; use `select()` |

`force=("mu", "dispersion")` overrides by name. The file and the layer's name record what was forced.
radiantarray's layer has no field for a note, so a forced export to it is refused; save the
`as_dielectric` file next to it and pass that.

Retrieve a nonmagnetic sample with `retrieve_nonmagnetic` before exporting it. The noise of μ is then
not counted against the layer.

## EdgeFEM

```python
from metaretrieval.interop import edgefem

edgefem.set_region(params, 101, result)  # ε and μ at the frequency in params
s = edgefem.from_sweep(frequency, matrices, air=(6e-3, 6e-3))  # ports back to the sample's faces
```

`set_region` accepts magnetic, lossy and negative materials. It needs
`MaxwellParams.set_eps_r_region`, and the ports for plane waves need `build_tem_port` or
`build_floquet_port`. Both ports are on EdgeFEM's `main` branch since
[#28](https://github.com/jman4162/EdgeFEM/pull/28) and in no release yet: 1.1.1 does not have them.

## Scripts and agents

`metaretrieval capabilities --json` lists fixtures, methods, verdicts and what is not supported.
Every other command takes `--json` too. The exit status is 0 when the numbers can be used, 1 when the
verdict says not to use them, and 2 when the input is wrong. Lengths and frequencies need a unit.

`result.save()` writes one JSON file with the schema `metaretrieval.result/1`: the S-parameters, the
corrections applied to them, every branch, the errors, the findings and the options. Nothing else is
needed to repeat the run or to draw the report.
