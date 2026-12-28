"""From a measured file with two hidden errors to a permittivity. Told in docs/tutorial.md.

python examples/ptfe.py            # prints the numbers, writes docs/figures
"""

from pathlib import Path

import numpy as np

import metaretrieval as mr
from metaretrieval import viz

ROOT = Path(__file__).parents[1]
FIGURES = ROOT / "docs" / "figures"
GUIDE = mr.RectangularWaveguide.standard("WR-187")
THICKNESS = 3e-3


def show(name, result):
    """Print the verdict, the findings and the medians."""
    eps, mu = np.nanmedian(result.epsilon.real), np.nanmedian(result.mu.real)
    print(f"{name}: {result.verdict}, eps' {eps:.3f}, mu' {mu:.3f}")
    for finding in result.findings:
        print(f"  {finding.code}: {finding.message}")


def main():
    """Retrieve, fit, correct, retrieve again."""
    s = mr.read_touchstone(ROOT / "tests" / "data" / "ptfe" / "wr187.s2p", GUIDE)

    raw = mr.retrieve(s, THICKNESS)
    show("as recorded", raw)

    fitted = mr.fit(s, THICKNESS)
    shifts = ", ".join(f"{1e3 * x:.3f}" for x in fitted.planes)
    print(
        f"fit: eps {fitted.epsilon.background:.4f}, planes {shifts} mm, "
        f"sign {fitted.reflection_sign:+d}, rms {fitted.rms:.4f}"
    )

    fixed = mr.retrieve(fitted.corrected(), THICKNESS, noise=0.003)
    show("corrected", fixed)
    print("\n".join(fixed.sparams.corrections))

    FIGURES.mkdir(exist_ok=True)
    for name, figure in {
        "ptfe-raw": raw.plot("material", title="As recorded"),
        "ptfe-fit": viz.plot_fit(fitted, title="One dielectric, two planes and a sign"),
        "ptfe-summary": fixed.plot("summary", title="PTFE in WR-187, after the corrections"),
    }.items():
        figure.savefig(FIGURES / f"{name}.png", dpi=130)


if __name__ == "__main__":
    main()
