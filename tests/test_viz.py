"""Figures and the HTML report show the numbers of the result, and mark what not to trust."""

import json
import re
from html.parser import HTMLParser

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle

from metaretrieval import (
    TEM,
    Debye,
    Dispersion,
    Layer,
    SParameters,
    SplitRing,
    Stack,
    Verdict,
    fit,
    fit_dispersion,
    retrieve,
    retrieve_nonmagnetic,
    viz,
)
from metaretrieval.viz import panels
from metaretrieval.viz.style import SIZES

F = np.linspace(2e9, 18e9, 161)
RING = Dispersion(1, (SplitRing(0.12, 9e9, 5e8),))


def noisy(s, noise=3e-3, source="simulated"):
    rng = np.random.default_rng(1)
    error = noise * (rng.normal(size=s.s.shape) + 1j * rng.normal(size=s.s.shape))
    return SParameters(s.frequency, s.s + error, s.fixture, source=source)


@pytest.fixture(scope="module")
def good():
    s = Stack([Layer(3e-3, 4.2 - 0.05j, RING)]).scattering(F, TEM())
    return retrieve(noisy(s), 3e-3, noise=3e-3)


@pytest.fixture(scope="module")
def ambiguous():
    f = np.linspace(9.6e9, 10.4e9, 81)
    water = Dispersion(3, (Debye(3.0, 1.2e-11),))
    return retrieve(noisy(Stack([Layer(40e-3, water)]).scattering(f, TEM())), 40e-3, noise=3e-3)


@pytest.fixture(scope="module")
def half_wave():
    s = Stack([Layer(8e-3, 4 - 0.02j)]).scattering(F, TEM())
    return retrieve(noisy(s), 8e-3, noise=3e-3)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def line(axes, label):
    return next(x for x in axes.lines if x.get_label() == label)


def hatched(axes):
    """Frequency ranges in gigahertz that carry a hatch."""
    return [
        (x.get_x(), x.get_x() + x.get_width())
        for x in axes.patches
        if isinstance(x, Rectangle) and x.get_hatch()
    ]


def test_material_shows_the_result(good):
    axes = good.plot("material").axes
    expected = [good.epsilon.real, good.mu.real, -good.epsilon.imag, -good.mu.imag]
    stds = [good.epsilon_std.real, good.mu_std.real, good.epsilon_std.imag, good.mu_std.imag]
    for ax, symbol, y, std in zip(axes, "εμεμ", expected, stds, strict=True):
        np.testing.assert_array_equal(line(ax, symbol).get_xdata(), F / 1e9)
        np.testing.assert_array_equal(line(ax, symbol).get_ydata(), y)
        (band,) = [c for c in ax.collections if isinstance(c, PolyCollection)]
        corners = band.get_paths()[0].vertices
        assert corners[:, 1].max() == pytest.approx((y + 2 * std).max())
        assert corners[:, 1].min() == pytest.approx((y - 2 * std).min())


def test_loss_points_up(good):
    """Loss is a negative imaginary part here, and is drawn as a positive number."""
    peak = np.argmax(line(good.plot("material").axes[3], "μ").get_ydata())
    assert F[peak] == pytest.approx(9e9, rel=0.02)


@pytest.mark.parametrize("kind", ["material", "sparams", "branches", "summary"])
def test_bad_frequencies_are_hatched_and_still_drawn(half_wave, kind):
    bad = ~half_wave.verdict_mask(*panels.USABLE)
    assert 0 < bad.sum() < bad.size
    axes = half_wave.plot(kind).axes[0]
    ranges = hatched(axes)
    inside = np.zeros(F.size, dtype=bool)
    for low, high in ranges:
        inside |= (low <= F / 1e9) & (high >= F / 1e9)
    np.testing.assert_array_equal(inside, bad)
    drawn = [x for x in axes.lines if len(x.get_xdata()) == F.size]
    assert all(np.isfinite(x.get_ydata()[bad]).any() for x in drawn)


def test_no_branch_means_no_single_answer(ambiguous):
    assert ambiguous.chosen is None
    axes = ambiguous.plot("material").axes
    names = {f"branch {panels.signed(c.branch)}" for c in ambiguous.likeliest()}
    drawn = [ax for ax in axes if len(ax.lines) >= 3]
    assert len(drawn) == 4
    for ax in drawn:
        assert names <= {x.get_label() for x in ax.lines}
        assert len({x.get_color() for x in ax.lines}) == 1
        assert hatched(ax)


def test_sparams_shows_data_and_refit(good):
    axes = good.plot("sparams").axes
    names = {ax.get_title("left"): ax for ax in axes}
    refit = good.refit()
    for title, a, b in (("Reflection", "s11", "s22"), ("Transmission", "s21", "s12")):
        ax = names[f"{title}, magnitude"]
        for name in (a, b):
            y = 20 * np.log10(np.abs(getattr(good.sparams, name)))
            np.testing.assert_allclose(line(ax, name.upper()).get_ydata(), y)
        y = 20 * np.log10(np.abs(getattr(refit, a)))
        np.testing.assert_allclose(line(ax, "refit").get_ydata(), y)


def test_branch_map_shows_every_candidate(good):
    ax = good.plot("branches").axes[0]
    for c in good.candidates:
        suffix = ", chosen" if c is good.best else ""
        shown = line(ax, f"branch {panels.signed(c.branch)}{suffix}")
        np.testing.assert_array_equal(shown.get_ydata(), c.index.real)


def test_verdict_strip_names_every_finding(half_wave):
    ax = half_wave.plot("verdict").axes[0]
    text = " ".join(t.get_text() for t in ax.texts)
    for finding in half_wave.findings:
        assert finding.code.replace("_", " ").capitalize() in text


def test_points_off_the_scale_are_marked():
    f = np.linspace(2e9, 18e9, 801)
    y = np.where(np.arange(f.size) == 80, 900.0, np.sin(f / 1e9))
    series = panels.Series("x", f, y, "epsilon")
    panel = panels.Panel("t", "x", (series,), panels.limits([series]))
    assert panel.limits[1] < 2
    assert panels.off_scale(panel) == 1


def test_masked_points_are_gaps(good):
    """A frequency without a value is a break in the line, not a zero."""
    s = good.sparams.s.copy()
    s[50] = 0
    result = retrieve(SParameters(F, s, TEM()), 3e-3)
    assert np.isnan(result.epsilon[50])
    figure = viz.compare({"a": result, "b": good})
    for ax in figure.axes:
        for x in ax.lines:
            if x.get_label() == "a" and len(x.get_ydata()) == F.size:
                assert np.isnan(x.get_ydata()[50])
    assert "NaN" not in viz.render(result)


@pytest.mark.parametrize("size", SIZES)
def test_size_presets_set_the_width(good, size):
    assert good.plot("material", size=size).get_figwidth() == SIZES[size][0]


def test_fit_and_dispersion_figures(good):
    s = Stack([Layer(3e-3, 4 - 0.1j)]).scattering(F, TEM())
    fitted = fit(noisy(s), 3e-3)
    axes = {ax.get_title("left"): ax for ax in viz.plot_fit(fitted).axes}
    misfit = np.abs(fitted.sparams.s11 - fitted.model().s11)
    np.testing.assert_allclose(line(axes["Reflection, misfit"], "S11").get_ydata(), misfit)
    curve = fit_dispersion(F, good.mu, ("split_ring",))
    figure = viz.plot_dispersion(curve, symbol="μ")
    drawn = [x.get_ydata() for ax in figure.axes for x in ax.lines if len(x.get_ydata()) == F.size]
    assert any(np.allclose(y, curve.model(F).real) for y in drawn)


def test_unknown_names_are_refused(good):
    with pytest.raises(ValueError, match="unknown plot 'smith'"):
        good.plot("smith")
    with pytest.raises(ValueError, match="unknown size"):
        good.plot("material", size="a4")


def test_save_figure_writes_each_format(good, tmp_path):
    paths = viz.save_figure(good.plot(), tmp_path / "v1.2", ("pdf", "png", "svg"))
    assert [p.name for p in paths] == ["v1.2.pdf", "v1.2.png", "v1.2.svg"]
    assert all(p.stat().st_size > 1000 for p in paths)


class Page(HTMLParser):
    """Checks that tags nest, and collects what a browser would load."""

    VOID = ("meta", "link", "img", "br", "input")

    def __init__(self, text):
        super().__init__()
        self.open, self.tags, self.loads, self.text = [], [], [], ""
        self.feed(text)
        assert self.open == []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        self.loads += [v for k, v in attrs if k in ("src", "href", "action")]
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.text += data


def numbers(html):
    return json.loads(re.search(r'id="data">(.*?)</script>', html, re.DOTALL).group(1))


def test_report_carries_the_numbers(good, tmp_path):
    path = good.report(tmp_path / "r.html", title="Loop cell")
    html = path.read_text("utf-8")
    page, data = Page(html), numbers(html)
    assert page.loads == [], "the page must not need anything else"
    assert "Loop cell" in page.text
    assert "Local model supported" in page.text
    np.testing.assert_allclose(data["x"], F / 1e9, rtol=1e-5)
    drawn = {p["series"][0]["name"]: p["series"][0] for p in data["panels"][:2]}
    np.testing.assert_allclose(drawn["ε"]["y"], good.epsilon.real, rtol=1e-5)
    np.testing.assert_allclose(drawn["μ"]["std"], good.mu_std.real, rtol=1e-5)
    assert len(data["panels"]) == sum(tag == "svg" and "data-panel" in a for tag, a in page.tags)
    assert sum(tag == "tr" for tag, _ in page.tags) >= F.size


def test_report_marks_bad_ranges_and_lists_findings(half_wave):
    page = Page(viz.render(half_wave))
    boxes = [a for tag, a in page.tags if tag == "rect" and a.get("class") == "flagged"]
    plots = sum(tag == "svg" and "data-panel" in a for tag, a in page.tags)
    assert len(boxes) == plots * len(panels.flagged(half_wave))
    for finding in half_wave.findings:
        assert finding.message in page.text


def test_report_without_a_branch(ambiguous):
    html = viz.render(ambiguous)
    page = Page(html)
    assert "No branch was chosen" in page.text
    assert ", chosen" not in page.text
    assert len(numbers(html)["panels"][0]["series"]) == 3


def test_report_of_a_nonmagnetic_retrieval():
    s = Stack([Layer(8e-3, 4 - 0.02j)]).scattering(F, TEM())
    page = Page(viz.render(retrieve_nonmagnetic(noisy(s), 8e-3)))
    assert "with μ = 1" in page.text
    assert "μ from 1" not in page.text


def test_report_escapes_what_the_file_says(good):
    evil = '</script><script>alert(1)</script><img src=x onerror="alert(2)">'
    result = retrieve(noisy(good.sparams, 0, source=evil), 3e-3)
    page = Page(viz.render(result, title=evil))
    assert sum(tag == "script" for tag, _ in page.tags) == 2
    assert not any(tag == "img" for tag, _ in page.tags)
    assert evil in page.text


def test_spans_reach_halfway_to_the_next_good_point():
    f = np.array([1.0, 2, 3, 4, 5])
    assert panels.spans([0, 1, 1, 0, 1], f) == ((1.5, 3.5), (4.5, 5.0))
    assert panels.spans([0] * 5, f) == ()


def test_worst_finding_comes_first(half_wave):
    order = list(Verdict)
    ranks = [order.index(row.verdict) for row in panels.rows(half_wave)]
    assert ranks == sorted(ranks, reverse=True)
