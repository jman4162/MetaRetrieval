"""Polypyrrole composites measured in five waveguide bands: a blind test.

    python benchmarks/heldout.py <2024_06_26_CIDET_VO2_SPARAM_PPY.zip> [out.json]

The archive belongs to the record the PTFE files come from (doi:10.5281/zenodo.15357037,
CC BY 4.0). This script and its expectations were committed before any number in the archive was
read; only the file names had been seen. The code of the package was frozen at that commit.

Expected, for the 2 mm samples in the four bands where PTFE gave good fits:

1. The fit finds the reflection sign reversed, as it is for PTFE.
2. After the corrections, the median of mu' is within 0.05 of 1. Polypyrrole is not magnetic.
3. Where two bands meet, eps' of the two samples agrees within 5 %.
4. The empty holder gives eps' within 0.02 of 1.
5. WR-62 is called inconsistent, as it is for PTFE.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from metaretrieval import RectangularWaveguide, Verdict, fit, read_touchstone, retrieve

THICKNESS = 2e-3
EVERY = 40
# In order of frequency. The files named WR248 cover the band of WR-284.
BANDS = {"WR248": "WR-284", "WR187": "WR-187", "WR137": "WR-137", "WR90": "WR-90", "WR62": "WR-62"}
EDGE = 0.1  # share of the band averaged at each end


def measure(path: Path) -> dict[str, Any]:
    """Retrieve one file: as recorded, by the fit, and again after the corrections."""
    found = re.search(r"(WR\d+)_(.+)_2mm", path.name)
    assert found is not None
    band, sample = BANDS[found[1]], found[2].replace("-", "_").upper()
    s = read_touchstone(path, RectangularWaveguide.standard(band)).select(every=EVERY)
    raw = retrieve(s, THICKNESS)
    fitted = fit(s, THICKNESS, epsilon_poles=() if sample == "AIR" else ("debye",))
    fixed = retrieve(fitted.corrected(), THICKNESS)
    count = max(3, round(EDGE * s.frequency.size))
    middle = complex(fitted.epsilon(np.array([np.median(s.frequency)]))[0])
    out: dict[str, Any] = {
        "sample": sample,
        "band": band,
        "raw_verdict": str(raw.verdict),
        "raw_codes": sorted({f.code for f in raw.findings}),
        "sign": fitted.reflection_sign,
        "rms": fitted.rms,
        "rms_other_sign": fitted.rms_other_sign,
        "planes_mm": [1e3 * x for x in fitted.planes],
        "fit_verdict": str(fitted.verdict),
        "fit_eps": [middle.real, middle.imag],
        "verdict": str(fixed.verdict),
        "codes": sorted({f.code for f in fixed.findings}),
        "supported": float(fixed.verdict_mask(Verdict.LOCAL_MODEL_SUPPORTED).mean()),
        "branch": None if fixed.chosen is None else fixed.best.branch,
    }
    if fixed.chosen is not None:
        eps, mu = fixed.epsilon, fixed.mu
        out |= {
            "eps": [float(np.nanmedian(eps.real)), float(np.nanmedian(eps.imag))],
            "mu": [float(np.nanmedian(mu.real)), float(np.nanmedian(mu.imag))],
            "low": float(np.nanmedian(eps.real[:count])),
            "high": float(np.nanmedian(eps.real[-count:])),
        }
    return out


def judge(rows: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    """Each expectation with the number of cases that met it and the number tried."""
    good = [r for r in rows if r["band"] != "WR-62" and r["sample"] != "AIR"]
    air = [r for r in rows if r["sample"] == "AIR"]
    last = [r for r in rows if r["band"] == "WR-62"]
    at = {(r["sample"], r["band"]): r for r in good}
    names = list(BANDS.values())[:4]
    pairs = [
        (at[sample, a].get("high"), at[sample, b].get("low"))
        for sample in sorted({r["sample"] for r in good})
        for a, b in itertools.pairwise(names)
    ]
    close = [a is not None and b is not None and abs(a / b - 1) <= 0.05 for a, b in pairs]
    return [
        ("sign found reversed", sum(r["sign"] < 0 for r in good), len(good)),
        (
            "mu' within 0.05 of 1",
            sum("mu" in r and abs(r["mu"][0] - 1) <= 0.05 for r in good),
            len(good),
        ),
        ("eps' agrees within 5 % between bands", sum(close), len(close)),
        (
            "empty holder within 0.02 of 1",
            sum(abs(r["fit_eps"][0] - 1) <= 0.02 for r in air),
            len(air),
        ),
        (
            "WR-62 called inconsistent",
            sum(r["fit_verdict"] == "INCONSISTENT_DATA" for r in last),
            len(last),
        ),
    ]


def main(archive: str, out: str | None = None) -> None:
    """Run every file and print the table and the five counts."""
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if re.search(r"WR\d+_.+_2mm\.s2p$", m.filename)]
        rows = []
        for m in members:
            path = Path(folder) / Path(m.filename).name
            path.write_bytes(z.read(m))
            rows.append(measure(path))
    order = list(BANDS.values())
    rows.sort(key=lambda r: (r["sample"], order.index(r["band"])))
    for r in rows:
        eps, mu = r.get("eps", [np.nan] * 2), r.get("mu", [np.nan] * 2)
        print(
            f"{r['sample']:14s} {r['band']:7s} sign {r['sign']:+d} rms {r['rms']:.3f}/"
            f"{r['rms_other_sign']:.3f}  fit {r['fit_eps'][0]:6.3f}{r['fit_eps'][1]:+.3f}j  "
            f"eps {eps[0]:6.3f}{eps[1]:+.3f}j mu {mu[0]:.3f}{mu[1]:+.3f}j  "
            f"{r['supported']:4.0%}  {r['fit_verdict']} / {r['verdict']} {r['codes']}"
        )
    counts = judge(rows)
    for name, met, tried in counts:
        print(f"{met:3d} of {tried:2d}  {name}")
    if out:
        text = json.dumps({"rows": rows, "expectations": counts}, indent=1)
        Path(out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
