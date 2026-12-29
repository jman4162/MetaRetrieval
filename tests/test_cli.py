"""The command line, run in this process."""

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest

mpl.use("Agg")

from metaretrieval import (
    TEM,
    FreeSpace,
    Layer,
    RectangularWaveguide,
    Stack,
    __version__,
    cli,
    load_result,
    write_touchstone,
)
from metaretrieval.interop import DielectricLayer

PTFE = Path(__file__).parent / "data" / "ptfe"
F = np.linspace(8e9, 12e9, 81)


@pytest.fixture
def slab(tmp_path):
    s = Stack([Layer(2e-3, 3.5 - 0.07j)]).scattering(F, TEM())
    return str(write_touchstone(tmp_path / "slab.s2p", s))


def run(capsys, *args):
    status = cli.main([str(a) for a in args])
    out, err = capsys.readouterr()
    return status, out, err


@pytest.mark.parametrize(
    ("text", "value"), [("3mm", 3e-3), ("0.12 in", 3.048e-3), ("50um", 5e-5), ("1e-3m", 1e-3)]
)
def test_lengths(text, value):
    assert cli.length(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["3", "mm", "3 parsec", "3GHz", ""])
def test_a_length_needs_its_unit(text):
    with pytest.raises(argparse.ArgumentTypeError, match="such as 3mm"):
        cli.length(text)


def test_fixtures():
    assert cli.fixture("tem") == TEM()
    assert cli.fixture("tm:30") == FreeSpace(np.radians(30), "TM")
    assert cli.fixture("wr90") == RectangularWaveguide.standard("WR-90")
    assert cli.fixture("guide:22.86mm") == RectangularWaveguide(22.86e-3)
    for bad in ("te", "te:95", "WR-1", "coax", "guide:4"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.fixture(bad)


def test_retrieve_prints_the_answer(capsys, slab):
    status, out, _ = run(capsys, "retrieve", slab, "-d", "2mm", "-x", "tem")
    assert status == 0
    assert "LOCAL_MODEL_SUPPORTED" in out
    assert "eps 3.5 - 0.07j, mu 1 - 0j" in out


def test_retrieve_writes_every_file(capsys, slab, tmp_path):
    names = {"-o": "r.json", "--report": "r.html", "--plot": "r.png", "--layer": "l.json"}
    files = [x for flag, name in names.items() for x in (flag, tmp_path / name)]
    status, out, err = run(capsys, "retrieve", slab, "-d", "2mm", "-x", "tem", "--json", *files)
    assert (status, err) == (0, "")
    data = json.loads(out)
    assert data["schema"] == "metaretrieval.result/1"
    assert set(data["files"]) == {"result", "report", "plot", "layer"}
    assert all(Path(p).stat().st_size > 100 for p in data["files"].values())
    result = load_result(tmp_path / "r.json")
    np.testing.assert_allclose(result.epsilon, 3.5 - 0.07j, rtol=1e-6)
    assert DielectricLayer.load(tmp_path / "l.json").eps_r == pytest.approx(3.5)

    status, out, _ = run(capsys, "report", tmp_path / "r.json", tmp_path / "again.html")
    assert status == 0
    assert (tmp_path / "again.html").read_text("utf-8").startswith("<!DOCTYPE html>")
    run(capsys, "report", tmp_path / "r.json", tmp_path / "again.png")
    assert (tmp_path / "again.png").read_bytes().startswith(b"\x89PNG")


def test_measured_ptfe_from_warning_to_answer(capsys, tmp_path):
    base = ["-d", "3mm", "-x", "WR-187"]
    status, out, _ = run(capsys, "retrieve", PTFE / "wr187.s2p", *base)
    assert status == 1, "the sign is in doubt"
    assert "REFLECTION_SIGN" in out

    fixed = tmp_path / "fixed.s2p"
    status, out, _ = run(capsys, "fit", PTFE / "wr187.s2p", *base, "--corrected", fixed)
    assert status == 0
    assert "sign       reversed" in out

    status, out, _ = run(capsys, "retrieve", fixed, *base)
    assert status == 0
    assert "eps 2.059 - " in out
    status, out, _ = run(capsys, "retrieve", fixed, *base, "--json")
    assert [c.split()[0] for c in json.loads(out)["corrections"]] == ["sign", "reference"]

    status, out, _ = run(capsys, "fit", PTFE / "wr187.s2p", *base, "--json")
    assert json.loads(out)["reflection_sign"] == -1


def test_a_refused_layer_leaves_no_files(capsys, tmp_path):
    s = Stack([Layer(2e-3, 4, 1.5)]).scattering(F, TEM())
    path = write_touchstone(tmp_path / "magnetic.s2p", s)
    layer, report = tmp_path / "l.json", tmp_path / "r.html"
    base = ["retrieve", path, "-d", "2mm", "-x", "tem", "--reflection-sign-verified"]
    status, _, err = run(capsys, *base, "--layer", layer, "--report", report)
    assert status == 1
    assert "mu: the permeability is 1.5" in err
    assert not layer.exists()
    assert not report.exists()
    status, _, _ = run(capsys, *base, "--layer", layer, "--force", "mu")
    assert status == 0
    assert DielectricLayer.load(layer).forced[0].startswith("mu: ")


def test_corrections_are_applied_when_asked(capsys, tmp_path):
    s = Stack([Layer(2e-3, 3.5 - 0.07j)]).scattering(F, TEM())
    recorded = s.shift_planes(-1e-3, -2e-3).negate_reflection().conjugate()
    path = write_touchstone(tmp_path / "raw.s2p", replace(recorded, corrections=()))
    flags = ["--conjugate", "--negate-reflection", "--shift", "1mm", "2mm"]
    status, out, _ = run(capsys, "retrieve", path, "-d", "2mm", "-x", "tem", "--json", *flags)
    data = json.loads(out)
    assert status == 0
    assert len(data["corrections"]) == 3
    np.testing.assert_allclose(data["candidates"][1]["epsilon"]["re"], 3.5, rtol=1e-6)


def test_band_and_thinning(capsys, slab):
    flags = ["--band", "9GHz", "11GHz", "--every", "2"]
    _, out, _ = run(capsys, "retrieve", slab, "-d", "2mm", "-x", "tem", "--json", *flags)
    f = json.loads(out)["frequency_hz"]
    assert (f[0], f[-1], len(f)) == (9e9, 11e9, 21)


def test_a_second_thickness_settles_the_branch(capsys, tmp_path):
    f = np.linspace(9.6e9, 10.4e9, 41)
    paths = []
    for d in (20e-3, 27e-3):
        s = Stack([Layer(d, 4 - 0.1j, 1.3)]).scattering(f, TEM()).negate_reflection()
        paths.append(write_touchstone(tmp_path / f"{d}.s2p", replace(s, corrections=())))
    base = ["retrieve", paths[0], "-d", "20mm", "-x", "tem", "--negate-reflection", "--json"]
    status, out, _ = run(capsys, *base)
    assert (status, json.loads(out)["verdict"]) == (1, "AMBIGUOUS_BRANCH")
    status, out, _ = run(capsys, *base, "--second", paths[1], "27mm")
    data = json.loads(out)
    assert (status, data["chosen_branch"]) == (0, 1)
    assert data["second"]["thickness_m"] == pytest.approx(27e-3)
    status, _, err = run(capsys, *base, "--second", paths[1], "27")
    assert status == 2
    assert "--second" in err


def test_wrong_input_is_status_two(capsys, slab, tmp_path):
    assert run(capsys, "retrieve", tmp_path / "none.s2p", "-d", "2mm", "-x", "tem")[0] == 2
    status, out, err = run(capsys, "retrieve", slab, "-d", "2mm", "-x", "tem", "--branch", "99")
    assert (status, out) == (2, "")
    assert "no branch 99" in err
    with pytest.raises(SystemExit) as caught:
        cli.main(["retrieve", slab, "-d", "2", "-x", "tem"])
    assert caught.value.code == 2


def test_capabilities(capsys):
    status, out, _ = run(capsys, "capabilities", "--json")
    data = json.loads(out)
    assert (status, data["version"]) == (0, __version__)
    assert "WR-90" in data["fixtures"]
    assert "anisotropic and bianisotropic samples" in data["not_supported"]
    assert "not supported:" in run(capsys, "capabilities")[1]


def test_the_module_runs_as_a_program():
    done = subprocess.run(
        [sys.executable, "-m", "metaretrieval.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == __version__
