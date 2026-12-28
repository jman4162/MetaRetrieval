"""Command line: retrieve, fit, report and capabilities.

Exit status: 0 when the numbers can be used, 1 when the run succeeded but the verdict says not to
use them, 2 when the input is wrong. With ``--json`` standard output is one JSON object and
messages go to standard error.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

import metaretrieval as mr
from metaretrieval.fixtures import WR_WIDTH_MM
from metaretrieval.interop.dielectric import FORCEABLE, ExportRefused, as_dielectric
from metaretrieval.result import SCHEMA

USABLE = (mr.Verdict.LOCAL_MODEL_SUPPORTED, mr.Verdict.EFFECTIVE_SLAB_ONLY)
_LENGTH = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "in": 25.4e-3, "mil": 25.4e-6}
_FREQUENCY = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12}


def length(text: str) -> float:
    """Read a length with its unit, such as ``3mm``."""
    return _quantity(text, _LENGTH, "a length such as 3mm")


def frequency(text: str) -> float:
    """Read a frequency with its unit, such as ``8.2GHz``."""
    return _quantity(text, _FREQUENCY, "a frequency such as 8.2GHz")


def _quantity(text: str, units: dict[str, float], wanted: str) -> float:
    match = re.fullmatch(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([A-Za-zµ]+)\s*", text)
    scale = units.get(match[2].lower()) if match else None
    if match is None or scale is None:
        raise argparse.ArgumentTypeError(f"{text!r} is not {wanted}")
    return float(match[1]) * scale


def fixture(text: str) -> mr.Fixture:
    """Read ``tem``, ``te:30``, ``tm:30``, ``WR-90`` or ``guide:22.86mm``."""
    kind, _, value = text.partition(":")
    try:
        if kind.lower() == "tem" and not value:
            return mr.TEM()
        if kind.lower() in ("te", "tm") and value:
            return mr.FreeSpace(math.radians(float(value)), "TE" if kind.lower() == "te" else "TM")
        if kind.lower() == "guide" and value:
            return mr.RectangularWaveguide(length(value))
        return mr.RectangularWaveguide.standard(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metaretrieval",
        description="Effective permittivity and permeability from the S-parameters of a slab.",
        epilog="Exit status: 0 usable, 1 the verdict says not to use the numbers, 2 wrong input.",
    )
    parser.add_argument("--version", action="version", version=mr.__version__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    data = argparse.ArgumentParser(add_help=False)
    data.add_argument("file", type=Path, help="Touchstone file (.s2p)")
    data.add_argument("-d", "--thickness", type=length, required=True, help="such as 3mm")
    data.add_argument(
        "-x",
        "--fixture",
        type=fixture,
        required=True,
        help="tem, te:30 or tm:30 (angle in degrees), WR-90, or guide:22.86mm",
    )
    data.add_argument("--band", type=frequency, nargs=2, metavar=("LOW", "HIGH"))
    data.add_argument("--every", type=int, default=1, metavar="N", help="use one point in N")
    data.add_argument(
        "--shift",
        type=length,
        nargs=2,
        metavar=("PORT1", "PORT2"),
        help="air between each reference plane and the sample",
    )
    data.add_argument("--negate-reflection", action="store_true", help="flip the sign of S11, S22")
    data.add_argument("--conjugate", action="store_true", help="the file uses exp(-iwt)")
    data.add_argument("--json", action="store_true", help="print one JSON object")

    errors = argparse.ArgumentParser(add_help=False)
    errors.add_argument("--thickness-std", type=length, default=0.0, metavar="LENGTH")

    one = commands.add_parser(
        "retrieve", parents=[data, errors], help="permittivity and permeability at each frequency"
    )
    one.add_argument("--nonmagnetic", action="store_true", help="assume a permeability of one")
    one.add_argument("--branch", type=int, help="extra turns of phase, to override the choice")
    one.add_argument("--period", type=length, help="cell size of a structured sample")
    one.add_argument(
        "--second",
        nargs=2,
        metavar=("S2P", "THICKNESS"),
        help="the same material in another thickness; --band, --every, --conjugate and "
        "--negate-reflection apply to both files, --shift to the first",
    )
    one.add_argument("--max-index", type=float, default=None, help="largest index to consider")
    one.add_argument("--noise", type=float, default=0.0, help="std of each part of S")
    one.add_argument("--plane-std", type=length, default=0.0, metavar="LENGTH")
    one.add_argument(
        "--reflection-sign-verified",
        action="store_true",
        help="a short circuit is known to read -1",
    )
    one.add_argument("-o", "--output", type=Path, help="save the full result as JSON")
    one.add_argument("--report", type=Path, metavar="HTML", help="write an interactive page")
    one.add_argument("--plot", type=Path, metavar="IMAGE", help="save the summary figure")
    one.add_argument("--layer", type=Path, metavar="JSON", help="export a plain dielectric layer")
    one.add_argument(
        "--force",
        action="append",
        default=[],
        choices=FORCEABLE,
        help="accept this problem in --layer, and record it there",
    )

    two = commands.add_parser(
        "fit", parents=[data, errors], help="one material, the plane offsets and the sign together"
    )
    pole = {"action": "append", "default": [], "choices": ("debye", "drude", "lorentz")}
    two.add_argument("--epsilon-pole", **pole)  # type: ignore[arg-type]
    two.add_argument("--magnetic", action="store_true", help="fit the permeability too")
    two.add_argument(
        "--mu-pole", action="append", default=[], choices=("debye", "lorentz", "split_ring")
    )
    two.add_argument("--fixed-planes", action="store_true", help="trust the reference planes")
    two.add_argument("--plot", type=Path, metavar="IMAGE", help="save the figure of the fit")
    two.add_argument(
        "--corrected", type=Path, metavar="S2P", help="write S with the fitted planes and sign"
    )

    three = commands.add_parser("report", help="page or figure from a saved result")
    three.add_argument("result", type=Path, help="JSON file written by retrieve -o")
    three.add_argument("output", type=Path, help=".html for the page, else an image")
    three.add_argument("--title", default="")

    four = commands.add_parser("capabilities", help="what this version can do")
    four.add_argument("--json", action="store_true", help="print one JSON object")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the exit status."""
    args = _parser().parse_args(argv)
    try:
        status: int = {
            "retrieve": _retrieve,
            "fit": _fit,
            "report": _report,
            "capabilities": _capabilities,
        }[args.command](args)
        return status
    except ExportRefused as error:
        print(f"metaretrieval: {args.layer} not written, {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"metaretrieval: {error}", file=sys.stderr)
        return 2


def _read(path: str | Path, args: argparse.Namespace) -> mr.SParameters:
    """Read one file, with the options that hold for every file of the setup."""
    s = mr.read_touchstone(path, args.fixture)
    if args.band or args.every != 1:
        low, high = args.band or (None, None)
        s = s.select(low, high, every=args.every)
    if args.conjugate:
        s = s.conjugate()
    return s.negate_reflection() if args.negate_reflection else s


def _load(args: argparse.Namespace) -> mr.SParameters:
    s = _read(args.file, args)
    return s.shift_planes(*args.shift) if args.shift else s


def _retrieve(args: argparse.Namespace) -> int:
    s = _load(args)
    options: dict[str, Any] = {
        "period": args.period,
        "branch": args.branch,
        "noise": args.noise,
        "thickness_std": args.thickness_std,
        "plane_std": args.plane_std,
    }
    if args.second:
        try:
            other = length(args.second[1])
        except argparse.ArgumentTypeError as error:
            raise ValueError(f"--second: {error}") from None
        options["second"] = _read(args.second[0], args), other
    if args.max_index is not None:
        options["max_index"] = args.max_index
    if args.nonmagnetic:
        result = mr.retrieve_nonmagnetic(s, args.thickness, **options)
    else:
        options["reflection_sign_verified"] = args.reflection_sign_verified
        result = mr.retrieve(s, args.thickness, **options)
    # The layer comes first: if it is refused, no other file is left behind.
    layer = None if args.layer is None else as_dielectric(result, force=args.force)
    written = {}
    if layer is not None:
        written["layer"] = layer.save(args.layer)
    if args.output:
        written["result"] = result.save(args.output)
    if args.report:
        written["report"] = result.report(args.report)
    if args.plot:
        result.plot("summary").savefig(args.plot, bbox_inches="tight")
        written["plot"] = args.plot
    if args.json:
        _print({**result.to_dict(), "files": {k: str(v) for k, v in written.items()}})
    else:
        print(_summary(result))
        for name, path in written.items():
            print(f"{name:10} {path}")
    return 0 if result.verdict in USABLE else 1


def _summary(result: mr.RetrievalResult) -> str:
    f = result.frequency
    lines = [
        (
            f"{result.sparams.source}: {result.thickness * 1e3:g} mm in {result.sparams.fixture}, "
            f"{f[0] / 1e9:.4g} to {f[-1] / 1e9:.4g} GHz, {f.size} points"
        ),
        f"verdict    {result.verdict}: {result.verdict.meaning}",
        f"branch     {result.branch_reason}",
    ]
    shown = result.likeliest() if result.chosen is None else [result.best]
    for c in shown:
        name = f"branch {c.branch}" if result.chosen is None else "median"
        lines.append(f"{name:10} eps {_median(c.epsilon)}, mu {_median(c.mu)}")
    for finding in result.findings:
        share = 1.0 if finding.where is None else float(np.mean(finding.where))
        lines.append(f"finding    {finding.code} ({share:.0%} of the band): {finding.message}")
    return "\n".join(lines)


def _median(x: Any) -> str:
    good = x[np.isfinite(x)]
    if not good.size:
        return "unknown"
    value = complex(np.median(good.real), np.median(good.imag))
    loss = 0.0 if abs(value.imag) < 1e-9 * abs(value) else value.imag  # round-off
    return f"{value.real:.4g} {'-' if loss <= 0 else '+'} {abs(loss):.3g}j"


def _fit(args: argparse.Namespace) -> int:
    s = _load(args)
    found = mr.fit(
        s,
        args.thickness,
        epsilon_poles=args.epsilon_pole,
        mu_poles=args.mu_pole if args.magnetic or args.mu_pole else None,
        planes=not args.fixed_planes,
        thickness_std=args.thickness_std,
    )
    if args.plot:
        from metaretrieval.viz import plot_fit

        plot_fit(found).savefig(args.plot, bbox_inches="tight")
    if args.corrected:
        mr.write_touchstone(args.corrected, found.corrected())
    if args.json:
        _print(found.to_dict())
    else:
        middle = np.array([float(np.median(s.frequency))])
        eps, mu = found.epsilon(middle), found.mu(middle)
        print(f"{s.source}: {args.thickness * 1e3:g} mm in {s.fixture}, {s.frequency.size} points")
        print(f"verdict    {found.verdict}: {found.verdict.meaning}")
        print(f"mid-band   eps {_median(eps)}, mu {_median(mu)}")
        print(f"planes     {found.planes[0] * 1e3:.4g} and {found.planes[1] * 1e3:.4g} mm")
        print(f"sign       {'reversed' if found.reflection_sign < 0 else 'as recorded'}")
        print(f"misfit     {found.rms:.3g} rms, {found.rms_other_sign:.3g} with the other sign")
        for finding in found.findings:
            print(f"finding    {finding.code}: {finding.message}")
    return 0 if found.verdict in USABLE else 1


def _report(args: argparse.Namespace) -> int:
    result = mr.load_result(args.result)
    if args.output.suffix.lower() in (".html", ".htm"):
        result.report(args.output, args.title)
    else:
        result.plot("summary", title=args.title).savefig(args.output, bbox_inches="tight")
    print(args.output)
    return 0


def _capabilities(args: argparse.Namespace) -> int:
    content = {
        "version": mr.__version__,
        "result_schema": SCHEMA,
        "convention": "exp(+jwt): loss is a negative imaginary part of eps and mu",
        "input": ["touchstone v1, two ports"],
        "model": "homogeneous, isotropic, symmetric slab at one angle of incidence",
        "fixtures": ["tem", "te:<degrees>", "tm:<degrees>", "guide:<width>", *WR_WIDTH_MM],
        "methods": ["retrieve", "retrieve --nonmagnetic", "fit"],
        "exports": ["edgecem", "radiantarray", "edgefem"],
        "verdicts": {str(v): v.meaning for v in mr.Verdict},
        "not_supported": [
            "anisotropic and bianisotropic samples",
            "samples with different faces",
            "surface impedance of sheets",
            "synthesis of a cell from a wanted material",
        ],
    }
    if args.json:
        _print(content)
        return 0
    for key, value in content.items():
        print(f"{key.replace('_', ' ')}:")
        items = value if isinstance(value, list) else [value]
        if isinstance(value, dict):
            items = [f"{k}: {v}" for k, v in value.items()]
        for item in items:
            print(f"  {item}")
    return 0


def _print(content: dict[str, Any]) -> None:
    print(json.dumps(content, allow_nan=False))


if __name__ == "__main__":
    sys.exit(main())
