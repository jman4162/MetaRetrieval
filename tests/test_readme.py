"""The README's numbers, version, links and example, checked against their sources."""

import re
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
REPO = "https://github.com/jman4162/MetaRetrieval"


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


README = read("README.md")


def test_one_version_everywhere():
    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    assert re.search(r"^version: (\S+)$", read("CITATION.cff"), re.MULTILINE)[1] == version
    assert re.search(r"version += \{(\S+)\}", README)[1] == version


def test_one_release_date():
    heading = re.search(r"^## (\S+) \((.+)\)$", read("CHANGELOG.md"), re.MULTILINE)
    released = re.search(r'^date-released: "(\S+)"$', read("CITATION.cff"), re.MULTILINE)
    assert heading[2] == released[1]


def test_the_doi_belongs_to_the_version_cited():
    """A new version has no DOI until it is released; until then cite the one for all versions."""
    entries = re.findall(r"value: (\S+)\n +description: (.+)", read("CITATION.cff"))
    dois = {description: doi for doi, description in entries}
    version = re.search(r"version += \{(\S+)\}", README)[1]
    cited = re.search(r"doi += \{(\S+)\}", README)[1]
    assert cited == dois.get(f"version {version}", dois["all versions"])
    assert f"badge/DOI/{dois['all versions']}.svg" in README


def test_the_score_is_the_one_on_the_validation_page():
    met, total = re.search(r"(\d+) of (\d+) checks with a bar", read("docs/validation.md")).groups()
    assert f"validation-{met}%20of%20{total}%20checks%20met" in README
    assert f"{met} of {total} checks with a bar are met" in README


@pytest.mark.parametrize(
    ("here", "there"),
    [
        ("largest relative error 4e-14", "largest 4e-14"),
        ("resonances 2.3% and 1.9% apart", "2.3% apart"),
        ("resonances 2.3% and 1.9% apart", "1.9% apart"),
        ("ε′ from 1.9995 to 2.0733", "ε′ 1.9995"),
        ("ε′ from 1.9995 to 2.0733", "ε′ 2.0733"),
        ("in 6 of 12 cases", "| 6 of 12 | **no** |"),
        ("6,111 right, 4,217 left open", "6,111 right, 4,217 left open"),
        (
            "71 chosen but rejected by the verdict, 1 wrong",
            "71 chosen but rejected by the verdict, 1 wrong",
        ),
    ],
)
def test_results_are_quoted_from_the_validation_page(here, there):
    assert here in README
    assert there in read("docs/validation.md")


def test_the_slab_error_is_the_largest_of_the_seven():
    errors = re.findall(
        r"^\| EdgeFEM slab.*\| within ([\d.]+)% \|", read("docs/validation.md"), re.MULTILINE
    )
    assert len(errors) == 7
    assert f"within {max(map(float, errors))}% up to 10 GHz" in README


def test_links_work_outside_github_and_point_at_files():
    targets = re.findall(r"\]\(([^)\s]+)\)", README) + re.findall(r'src="([^"]+)"', README)
    assert [t for t in targets if not t.startswith(("https://", "#"))] == []
    raw = "https://raw.githubusercontent.com/jman4162/MetaRetrieval/main/"
    for target in targets:
        for prefix in (f"{REPO}/blob/main/", raw):
            if target.startswith(prefix):
                assert (ROOT / target.removeprefix(prefix).split("#")[0]).is_file(), target


def test_the_quick_start_runs_and_gives_the_table(tmp_path, monkeypatch):
    shutil.copy(ROOT / "tests" / "data" / "ptfe" / "wr187.s2p", tmp_path)
    monkeypatch.chdir(tmp_path)
    code = next(b for b in re.findall(r"```python\n(.*?)```", README, re.DOTALL) if "wr187" in b)
    names = {}
    exec(code, names)  # noqa: S102 - the README is ours
    for name, digits in (("raw", 2), ("result", 3)):
        result = names[name]
        assert f"{name}.verdict  # {result.verdict}\n" in code
        eps, mu = (np.nanmedian(x.real) for x in (result.epsilon, result.mu))
        assert f"| {eps:.{digits}f} | {mu:.{digits}f} | `{result.verdict}`" in README
    assert {p.name for p in tmp_path.iterdir()} >= {"summary.png", "report.html", "result.json"}
