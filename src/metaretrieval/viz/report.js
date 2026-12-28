"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const plots = [...document.querySelectorAll("svg[data-panel]")];
const tip = document.querySelector(".tip");
const last = data.x.length - 1;
let at = Math.floor(last / 2);

function number(value) {
  if (value === null) return "none";
  return String(Number(value.toPrecision(4))).replace("-", "\u2212");
}

function nearest(x) {
  let low = 0, high = last;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (data.x[middle] < x) low = middle; else high = middle;
  }
  return x - data.x[low] < data.x[high] - x ? low : high;
}

function hide() {
  tip.style.display = "none";
  document.querySelectorAll(".cross, .dot").forEach((e) => { e.style.visibility = "hidden"; });
}

/* The crosshair moves in every panel, the values show beside the one in use. */
function show(index, active) {
  at = Math.max(0, Math.min(last, index));
  for (const svg of plots) {
    const panel = data.panels[svg.dataset.panel];
    const x = data.left + (data.x[at] - data.low) / (data.high - data.low) * (panel.right - data.left);
    const cross = svg.querySelector(".cross");
    cross.setAttribute("x1", x);
    cross.setAttribute("x2", x);
    cross.style.visibility = "visible";
    svg.querySelectorAll(".dot").forEach((dot, k) => {
      const y = panel.series[k].y[at];
      const inside = y !== null && y >= panel.low && y <= panel.high;
      dot.style.visibility = inside ? "visible" : "hidden";
      if (!inside) return;
      dot.setAttribute("cx", x);
      dot.setAttribute("cy", data.bottom - (y - panel.low) / (panel.high - panel.low) * (data.bottom - data.top));
    });
    if (svg === active) label(svg, panel, x);
  }
}

function label(svg, panel, x) {
  tip.replaceChildren();
  const head = document.createElement("div");
  head.textContent = `${number(data.x[at])} ${data.unit}, ${data.verdicts[at]}`;
  tip.append(head);
  for (const series of panel.series) {
    const row = document.createElement("div");
    const key = document.createElement("i");
    const value = document.createElement("b");
    key.style.background = `var(--${series.role})`;
    value.textContent = number(series.y[at]);
    if (series.std && series.std[at] !== null) value.textContent += ` \u00b1 ${number(series.std[at])}`;
    row.append(key, panel.series.length === 1 ? panel.label : series.name, value);
    tip.append(row);
  }
  tip.style.display = "block";
  const box = svg.getBoundingClientRect();
  const left = box.left + x / data.width * box.width;
  const flip = left + tip.offsetWidth + 24 > window.innerWidth;
  tip.style.left = `${Math.max(4, flip ? left - tip.offsetWidth - 14 : left + 14)}px`;
  tip.style.top = `${Math.max(4, Math.min(box.top + 24, window.innerHeight - tip.offsetHeight - 8))}px`;
}

for (const svg of plots) {
  const panel = data.panels[svg.dataset.panel];
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * data.width;
    const share = (x - data.left) / (panel.right - data.left);
    show(nearest(data.low + share * (data.high - data.low)), svg);
  });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => { if (svg.matches(":focus-visible")) show(at, svg); });
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (event.key === "Escape") hide();
    if (!step) return;
    event.preventDefault();
    show(at + step * (event.shiftKey ? 10 : 1), svg);
  });
}
window.addEventListener("scroll", hide, { passive: true });

const button = document.getElementById("theme");
const dark = () => getComputedStyle(document.documentElement).colorScheme === "dark";
const name = () => { button.textContent = dark() ? "Light mode" : "Dark mode"; };
button.hidden = false;
button.addEventListener("click", () => {
  document.documentElement.dataset.theme = dark() ? "light" : "dark";
  name();
});
name();
