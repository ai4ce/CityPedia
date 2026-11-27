/* Demo 3: all-class grounding on the public test sets (the cases of the paper figure). */
(function () {
  "use strict";
  const CP = window.CP;
  const { el, pct, rgba, buttonGroup, viewer, fillCells, cell, GRID } = CP.ui;
  const host = document.getElementById("ground-body");
  if (!host || !CP.public) return;

  const P = CP.public;
  const rows = P.grounding;
  const METHODS = [
    { id: "none", label: "Image" },
    { id: "gt", label: "Ground truth" },
    { id: "naive", label: "PatchSAE, best atom" },
    { id: "graph", label: "CityPedia" },
  ];
  const FILL_ALPHA = 0.8;
  const FADE = "rgba(255,255,255,0.6)";

  const state = { row: rows[0], method: "graph", only: null };
  const view = viewer();
  const legend = el("div", { class: "legendline" });
  const info = el("div", { class: "card" });
  const hover = el("p", { class: "muted", text: "Move over the image to read the label of a patch." });

  function color(row, index) {
    return P.colors[row.classes[index]] || "#8A8B8F";
  }

  function paint() {
    const row = state.row;
    view.paint((ctx, w, h) => {
      if (state.method === "none") return;
      const grid = row.maps[state.method];
      fillCells(ctx, [0, 0, w, h], (r, c) => {
        const label = cell(grid, r, c);
        if (label === P.none) return FADE;
        if (state.only !== null && label !== state.only) return FADE;
        return rgba(color(row, label), FILL_ALPHA);
      });
    });
  }

  function renderLegend() {
    const row = state.row;
    const present = new Set();
    for (const key of ["gt", "naive", "graph"]) for (const line of row.maps[key]) for (const v of line) if (Number(v) !== P.none) present.add(Number(v));
    legend.replaceChildren(
      ...[...present].sort((a, b) => a - b).map((index) =>
        el("button", { class: "classchip", type: "button", "aria-pressed": String(state.only === index),
          onclick: () => { state.only = state.only === index ? null : index; renderLegend(); paint(); } },
          el("i", { style: `background:${color(row, index)}` }), row.classes[index])));
  }

  function renderInfo() {
    const row = state.row;
    info.replaceChildren(
      el("h3", { text: `${row.name}, image ${row.image_id}` }),
      el("div", { class: "big" },
        el("div", {}, el("b", { text: pct(row.agreement.graph, 0) }), "patches where CityPedia agrees with the ground truth"),
        el("div", {}, el("b", { text: pct(row.agreement.naive, 0) }), "for PatchSAE, best atom")),
      el("p", { class: "muted", text: `Macro IoU on the whole ${row.name} test set: CityPedia ${row.macro_iou.graph.toFixed(3)}, PatchSAE best atom ${row.macro_iou.naive.toFixed(3)}.` }),
      hover);
  }

  function pick(index) {
    state.row = rows[index];
    state.only = null;
    view.show(state.row.img, state.row.size, `${state.row.name} test image ${state.row.image_id}`);
    renderLegend();
    renderInfo();
    paint();
  }

  view.canvas.addEventListener("mousemove", (event) => {
    const rect = view.canvas.getBoundingClientRect();
    const c = Math.min(GRID - 1, Math.floor(((event.clientX - rect.left) / rect.width) * GRID));
    const r = Math.min(GRID - 1, Math.floor(((event.clientY - rect.top) / rect.height) * GRID));
    const name = (key) => {
      const label = cell(state.row.maps[key], r, c);
      return label === P.none ? "no label" : state.row.classes[label];
    };
    hover.textContent = `Patch (${r + 1}, ${c + 1}): ground truth ${name("gt")}, PatchSAE ${name("naive")}, CityPedia ${name("graph")}.`;
  });

  const methods = buttonGroup(METHODS, "chip", (id) => { state.method = id; paint(); });
  const picker = buttonGroup(rows.map((row, i) => ({ id: String(i), label: `${row.name} ${(i % 2) + 1}` })), "chip", (id) => pick(Number(id)));

  host.append(
    picker.root,
    el("div", { class: "demo" },
      el("div", {}, view.root, methods.root, legend),
      el("div", {}, info,
        el("p", { class: "muted", text: "The six images are the cases of the paper figure. They are illustrative best cases for CityPedia, chosen by a fixed rule. A patch without a label shows the faded image." }))));
  methods.select(state.method, true);
  picker.select("0", true);
  pick(0);
})();
