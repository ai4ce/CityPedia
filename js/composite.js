/* Composite query demos: one on the public benchmarks and one on NYC frames. Each layer is a patch map that the paper computed on stored codes. */
(function () {
  "use strict";
  const CP = window.CP;
  const { el, fmt, rgba, buttonGroup, viewer, fillCells, outlineCell, cell, sigmoid, GRID } = CP.ui;
  const C = CP.colors;
  const host = document.getElementById("comp-body");
  const nycHost = document.getElementById("nyc-comp-body");
  if (!host || !nycHost || !CP.nyc || !CP.public) return;

  // ── Constants ──────────────────────────────────────────────────────
  const PROB_FLOOR = 0.5;
  const COSINE_FLOOR = 0.3;
  const PRODUCT_FLOOR = 0.3;
  const RADAR_C = 240;            // half the side of the radar drawing, in SVG units
  const RADAR_R = 156;            // radius of AP = 1
  const RADAR_MIN = 0.1;          // AP at the center: the radial axis does not start at 0, so that the differences get more room
  const RADAR_NUM = 170;          // radius of the query numbers
  const RADAR_ARC = 184;          // radius of the dataset arcs
  const RADAR_NAME = 194;         // radius of the dataset names
  const RADAR_SIDE = 40;          // a name this far left or right of the center grows away from the drawing
  const RADAR_ARC_GAP = 0.05;     // radians left open between two dataset arcs
  const RADAR_RINGS = [0.2, 0.4, 0.6, 0.8, 1];
  const RANK_LABEL = { zeroshot: "Zero-shot retrieval with CLIP", ours: "CityPedia" };

  // ── Helpers ────────────────────────────────────────────────────────
  function legend(items) {
    return el("div", { class: "legendline" }, items.map(([color, text]) => el("span", {}, el("i", { style: `background:${color}` }), text)));
  }

  function dim(ctx, box, valid) {
    fillCells(ctx, box, (r, c) => (cell(valid, r, c) ? null : "rgba(20,20,20,0.55)"));
  }

  function strength(value, floor) {
    return 0.25 + 0.5 * Math.min(1, Math.max(0, (value - floor) / (1 - floor)));
  }

  function kv(pairs) {
    return el("dl", { class: "kv" }, pairs.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", {}, v)]));
  }

  function answerTag(answer) {
    const yes = String(answer).startsWith("yes");
    return el("span", { class: "tag " + (yes ? "ok" : "warn"), text: `Human expert: ${answer}` });
  }

  function thumbStrip(frames, onPick) {
    const buttons = new Map();
    const root = el("div", { class: "thumbs four" }, frames.map((f) => {
      const button = el("button", { class: "thumb", type: "button", "aria-pressed": "false", onclick: () => onPick(f.id) },
        el("img", { src: f.img, alt: `Camera ${f.camera}`, loading: "lazy" }), el("span", { class: "cap", text: `cam ${f.camera}` }));
      buttons.set(f.id, button);
      return button;
    }));
    return { root, mark: (id) => buttons.forEach((b, key) => b.setAttribute("aria-pressed", String(key === id))) };
  }

  // ── Car in a bus lane (NYC) ────────────────────────────────────────
  function lanePanel() {
    const frames = CP.nyc.lane_frames;
    const view = viewer();
    const info = el("div", { class: "card" });
    const state = { frame: frames[0], layer: "both" };
    const layers = buttonGroup(
      [{ id: "none", label: "Frame" }, { id: "car", label: "Car" }, { id: "lane", label: "Bus lane" }, { id: "both", label: "Car in bus lane" }],
      "chip", (id) => { state.layer = id; paint(); });
    const strip = thumbStrip(frames, pick);

    function paint() {
      const f = state.frame;
      view.paint((ctx, w, h) => {
        const box = [0, 0, w, h];
        const car = (r, c) => cell(f.car, r, c) > 0;
        const lane = (r, c) => cell(f.region, r, c) === 1;
        if (state.layer === "car") fillCells(ctx, box, (r, c) => (car(r, c) ? rgba(C.blue, strength(sigmoid(cell(f.car, r, c)), 0.5)) : null));
        if (state.layer === "lane") fillCells(ctx, box, (r, c) => (lane(r, c) ? rgba(C.orange, 0.5) : null));
        if (state.layer === "both") {
          fillCells(ctx, box, (r, c) => (lane(r, c) && !car(r, c) ? rgba(C.orange, 0.22) : null));
          fillCells(ctx, box, (r, c) => (lane(r, c) && car(r, c) ? rgba(C.yellow, 0.62) : null));
          outlineCell(ctx, box, f.cell[0], f.cell[1], C.ink);
        }
        if (state.layer !== "none") dim(ctx, box, f.valid);
      });
    }

    function pick(id) {
      state.frame = frames.find((f) => f.id === id) || frames[0];
      const f = state.frame;
      view.show(f.img, f.size, `NYC traffic camera ${f.camera}, ${f.date} ${f.time}`);
      strip.mark(f.id);
      info.replaceChildren(
        el("h3", { text: `Camera ${f.camera}` }),
        kv([["Frame", `${f.date}, ${f.time}`], ["Query score", fmt(f.score, 2)], ["Rank source", "top frames of the query, limit per camera"]]),
        el("p", {}, answerTag(f.answer))
      );
      paint();
    }

    const root = el("div", { class: "demo" },
      el("div", {}, view.root, layers.root,
        legend([[rgba(C.blue, 0.6), "car evidence (head score above 0)"], [rgba(C.orange, 0.5), "bus-lane region"], [rgba(C.yellow, 0.7), "car patch inside the region"], ["rgba(20,20,20,0.55)", "masked rows (camera banner)"]])),
      el("div", {},
        info,
        el("p", { class: "muted", text: `${frames.length} judged frames from ${new Set(frames.map((f) => f.camera)).size} cameras. A matched frame is not a violation.` }),
        strip.root));
    layers.select(state.layer, true);
    pick(frames[0].id);
    return { root, pick };
  }

  // ── Street parking (NYC) ────────────────────────────
  function parkPanel() {
    const frames = CP.nyc.park_frames;
    const view = viewer();
    const info = el("div", { class: "card" });
    const state = { frame: frames[0], layer: "stay" };
    const layers = buttonGroup(
      [{ id: "none", label: "Frames" }, { id: "car", label: "Car" }, { id: "same", label: "Same appearance" }, { id: "stay", label: "Car that stays" }],
      "chip", (id) => { state.layer = id; paint(); });
    const strip = thumbStrip(frames, pick);

    function paint() {
      const f = state.frame;
      view.paint((ctx) => {
        for (const side of ["a", "b"]) {
          const box = f.boxes[side];
          const car = side === "a" ? f.car_a : f.car_b;
          if (state.layer === "car") fillCells(ctx, box, (r, c) => (cell(car, r, c) >= PROB_FLOOR ? rgba(C.blue, strength(cell(car, r, c), PROB_FLOOR)) : null));
          if (state.layer === "same") fillCells(ctx, box, (r, c) => (cell(f.cosine, r, c) >= COSINE_FLOOR ? rgba(C.green, strength(cell(f.cosine, r, c), COSINE_FLOOR)) : null));
          if (state.layer === "stay") {
            fillCells(ctx, box, (r, c) => (cell(f.product, r, c) >= PRODUCT_FLOOR ? rgba(C.yellow, strength(cell(f.product, r, c), PRODUCT_FLOOR)) : null));
            outlineCell(ctx, box, f.cell[0], f.cell[1], C.ink);
          }
          if (state.layer !== "none") dim(ctx, box, f.valid);
        }
      });
    }

    function pick(id) {
      state.frame = frames.find((f) => f.id === id) || frames[0];
      const f = state.frame;
      view.show(f.img, f.size, `NYC traffic camera ${f.camera}, ${f.date}, ${f.times.join(" and ")}`);
      strip.mark(f.id);
      info.replaceChildren(
        el("h3", { text: `Camera ${f.camera}, ${f.borough}` }),
        kv([["Frames", `${f.date}, ${f.times[0]} and ${f.times[1]}`], ["Pair score", fmt(f.score, 3)], ["Rule", f.rule ? "pass" : "fail"]]),
        el("p", {}, answerTag(f.answer))
      );
      paint();
    }

    const root = el("div", { class: "demo" },
      el("div", {}, view.root, layers.root,
        legend([[rgba(C.blue, 0.6), "car probability of the head"], [rgba(C.green, 0.6), "patch looks the same in both frames"], [rgba(C.yellow, 0.7), "car in both frames with the same appearance"]])),
      el("div", {},
        info,
        el("p", { class: "muted", text: `${frames.length} judged frame pairs from ${new Set(frames.map((f) => f.camera)).size} cameras.` }),
        strip.root));
    layers.select(state.layer, true);
    pick(frames[0].id);
    return { root, pick };
  }

  // ── c1 next to c2 (public benchmarks) ──────────────────────────────
  function publicPanel() {
    const examples = CP.public.composite.examples;
    const view = viewer();
    const ranks = el("div", { class: "ranks" });
    const info = el("div", { class: "card" });
    const state = { example: examples[0], image: null, layer: "comp" };
    const layers = buttonGroup([{ id: "none", label: "Image" }, { id: "a", label: "c1" }, { id: "b", label: "c2" }, { id: "comp", label: "c1 next to c2" }, { id: "gt", label: "Ground truth" }], "chip", (id) => { state.layer = id; paint(); });
    const picker = buttonGroup(examples.map((e, i) => ({ id: String(i), label: `${e.name}: ${e.a} next to ${e.b}` })), "chip", (id) => setExample(examples[Number(id)]));

    function paint() {
      const record = state.example.images[state.image];
      const colors = { a: C.blue, b: C.orange, comp: C.yellow, gt: C.green };
      view.paint((ctx, w, h) => {
        if (state.layer === "none") return;
        const grid = record[state.layer];
        fillCells(ctx, [0, 0, w, h], (r, c) => (cell(grid, r, c) ? rgba(colors[state.layer], 0.55) : null));
      });
    }

    function pickImage(id) {
      state.image = id;
      const e = state.example;
      const record = e.images[id];
      view.show(record.img, record.size, `${e.name} image ${id}`);
      for (const button of ranks.querySelectorAll(".rank")) button.setAttribute("aria-pressed", String(button.dataset.id === id));
      const count = (key) => record[key].reduce((sum, row) => sum + [...row].filter((v) => Number(v)).length, 0);
      info.replaceChildren(
        el("h3", { text: `Image ${id}` }),
        kv([[`Patches marked ${e.a}`, String(count("a"))], [`Patches marked ${e.b}`, String(count("b"))], [`Patches marked ${e.a} next to ${e.b}`, String(count("comp"))], ["Ground-truth patches", String(count("gt"))]]),
        el("p", {}, el("span", { class: "tag " + (record.correct ? "ok" : "warn"), text: record.correct ? "Annotations: correct" : "Annotations: wrong" }))
      );
      paint();
    }

    function rankRow(arm) {
      const e = state.example;
      return el("div", { class: "rank-row" },
        el("h4", {}, `${RANK_LABEL[arm]} `, el("span", { class: "muted", text: `AP ${fmt(e.summary.ap[arm], 3)}` })),
        el("div", { class: "cells" }, e.rows[arm].map((item, i) =>
          el("button", { class: "rank" + (item.correct ? "" : " wrong") + (i === 3 ? " gapcell" : ""), type: "button", "data-id": item.image_id, "aria-pressed": "false", onclick: () => pickImage(item.image_id) },
            el("img", { src: e.images[item.image_id].img, alt: `Rank ${item.rank}`, loading: "lazy" }), el("span", { class: "badge", text: `#${item.rank}` })))));
    }

    function setExample(example) {
      state.example = example;
      ranks.replaceChildren(
        el("p", { class: "muted", html: `Zero-shot prompt: &ldquo;${example.prompt}&rdquo;. Each row shows the top three images and the first wrong image after rank 3. An orange border marks an image that the annotations count as wrong.` }),
        rankRow("zeroshot"), rankRow("ours"));
      pickImage(example.rows.ours[0].image_id);
    }

    // All composite queries at once: one spoke per query, one outline per method, the same queries as a list, and one view per backbone.
    function overview() {
      const rows = CP.public.composite.table.filter((row) => row.clean);
      const extra = CP.backbones;
      const models = extra ? extra.models : [{ id: "clip", name: "CLIP" }];
      const apOf = (row, model) => (extra ? extra.ap[`${row.dataset}|${row.query}`][model.id] : row.ap);
      const angle = (i) => (i / rows.length) * 2 * Math.PI - Math.PI / 2;
      const at = (i, value, radius = RADAR_R) => [RADAR_C + Math.cos(angle(i)) * radius * value, RADAR_C + Math.sin(angle(i)) * radius * value];
      const pt = (xy) => xy.map((v) => v.toFixed(1)).join(",");
      const scale = (ap) => Math.max(0, (ap - RADAR_MIN) / (1 - RADAR_MIN));
      const dot = (i, ap) => at(i, scale(ap));
      const arc = (from, to) => {
        const half = Math.PI / rows.length - RADAR_ARC_GAP;
        const a0 = angle(from) - half, a1 = angle(to) + half;
        const xy = (a) => pt([RADAR_C + Math.cos(a) * RADAR_ARC, RADAR_C + Math.sin(a) * RADAR_ARC]);
        return `M${xy(a0)} A${RADAR_ARC} ${RADAR_ARC} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${xy(a1)}`;
      };
      const groups = [];
      rows.forEach((row, i) => {
        const last = groups[groups.length - 1];
        if (last && last.name === row.dataset) last.to = i; else groups.push({ name: row.dataset, from: i, to: i });
      });
      const key = (mark, text) => el("li", {}, el("i", { class: mark }), text);

      function radar(model, aps) {
        const outline = (arm) => aps.map((ap, i) => pt(dot(i, ap[arm]))).join(" ");
        const svg = [
          `<svg viewBox="0 0 ${RADAR_C * 2} ${RADAR_C * 2}" role="img" aria-label="Average precision of every composite query for zero-shot retrieval with ${model.name} and for CityPedia on ${model.name}">`,
          ...RADAR_RINGS.map((v) => `<circle class="ring" cx="${RADAR_C}" cy="${RADAR_C}" r="${(RADAR_R * scale(v)).toFixed(1)}"/>`),
          ...RADAR_RINGS.map((v) => { const [x, y] = at(0.5, scale(v)); return `<text class="tick" x="${x.toFixed(1)}" y="${y.toFixed(1)}">${v.toFixed(1)}</text>`; }),
          ...rows.map((_, i) => `<line class="spoke" data-i="${i}" x1="${RADAR_C}" y1="${RADAR_C}" x2="${at(i, 1)[0].toFixed(1)}" y2="${at(i, 1)[1].toFixed(1)}"/>`),
          ...groups.map((g) => `<path class="arc" d="${arc(g.from, g.to)}"/>`),
          ...groups.map((g) => { const mid = (g.from + g.to) / 2; const [x, y] = at(mid, 1, RADAR_NAME); const side = x > RADAR_C + RADAR_SIDE ? "start" : x < RADAR_C - RADAR_SIDE ? "end" : "middle"; return `<text class="set" style="text-anchor:${side}" x="${x.toFixed(1)}" y="${y.toFixed(1)}">${g.name}</text>`; }),
          `<polygon class="shape zs" points="${outline("zeroshot")}"/>`,
          `<polygon class="shape ours" points="${outline("ours")}"/>`,
          ...aps.map((ap, i) => { const a = dot(i, ap.zeroshot), b = dot(i, ap.ours); return `<line class="gain${ap.ours < ap.zeroshot ? " down" : ""}" data-i="${i}" x1="${a[0].toFixed(1)}" y1="${a[1].toFixed(1)}" x2="${b[0].toFixed(1)}" y2="${b[1].toFixed(1)}"/>`; }),
          ...aps.flatMap((ap, i) => [`<circle class="dot zs" data-i="${i}" cx="${dot(i, ap.zeroshot)[0].toFixed(1)}" cy="${dot(i, ap.zeroshot)[1].toFixed(1)}" r="4"/>`,
            `<circle class="dot ours" data-i="${i}" cx="${dot(i, ap.ours)[0].toFixed(1)}" cy="${dot(i, ap.ours)[1].toFixed(1)}" r="4"/>`]),
          ...rows.map((_, i) => { const [x, y] = at(i, 1, RADAR_NUM); return `<text class="num" data-i="${i}" x="${x.toFixed(1)}" y="${y.toFixed(1)}">${i + 1}</text>`; }),
          "</svg>"].join("");
        return el("div", { class: "radar" }, el("div", { html: svg }),
          el("ul", { class: "radar-key" }, key("sw zs", `Zero-shot (${model.name})`), key("sw ours", `CityPedia (${model.name})`), key("seg", "Gain in AP"), key("seg down", "Loss in AP")));
      }

      function queryList(aps) {
        const mean = (arm) => aps.reduce((sum, ap) => sum + ap[arm], 0) / aps.length;
        const change = (gain) => (gain < 0 ? "−" : "+") + fmt(Math.abs(gain), 3);
        const items = rows.map((row, i) => {
          const gain = aps[i].ours - aps[i].zeroshot;
          return el("li", { "data-i": String(i), tabindex: "0" },
            el("span", { class: "n", text: String(i + 1) }),
            el("span", { class: "q" }, el("b", { text: row.query.replace("-", " next to ") }), el("small", { text: row.dataset })),
            el("span", { class: "v zs", text: fmt(aps[i].zeroshot, 3) }),
            el("span", { class: "v ours", text: fmt(aps[i].ours, 3) }),
            el("span", { class: "d" + (gain < 0 ? " down" : ""), text: change(gain) }));
        });
        return el("ol", { class: "qlist" },
          el("li", { class: "head", "aria-hidden": "true" }, el("span", {}), el("span", { text: "Query" }),
            el("span", { class: "v" }, el("i", { class: "sw zs" }), "Zero-shot"), el("span", { class: "v" }, el("i", { class: "sw ours" }), "CityPedia"), el("span", { class: "d", text: "Change" })),
          ...items,
          el("li", { class: "total" }, el("span", {}), el("span", { class: "q" }, el("b", { text: `Mean of the ${rows.length} queries` })),
            el("span", { class: "v zs", text: fmt(mean("zeroshot"), 3) }), el("span", { class: "v ours", text: fmt(mean("ours"), 3) }),
            el("span", { class: "d" + (mean("ours") < mean("zeroshot") ? " down" : ""), text: change(mean("ours") - mean("zeroshot")) })));
      }

      const grid = el("div", { class: "overgrid" });
      const show = (id) => {
        const model = models.find((m) => m.id === id) || models[0];
        const aps = rows.map((row) => apOf(row, model));
        grid.replaceChildren(radar(model, aps), queryList(aps));
      };
      const picker = buttonGroup(models.map((m) => ({ id: m.id, label: m.name })), "chip", show);
      const root = el("div", { class: "card overview" },
        el("h3", { text: `All ${rows.length} composite queries with fitted heads` }),
        el("p", { class: "muted", text: `Average precision on the test set (k = 32, B = 10), one spoke per query. The radial axis starts at ${RADAR_MIN} at the center and ends at 1 at the rim. The thick segment on a spoke is the change from zero-shot retrieval to CityPedia.` + (models.length > 1 ? " Each backbone has its own SAE and its own heads, and zero-shot retrieval uses the output embedding of the same backbone." : "") }),
        models.length > 1 ? picker.root : null,
        grid);
      picker.select(models[0].id);
      const mark = (i) => root.querySelectorAll("[data-i]").forEach((node) => node.classList.toggle("on", node.dataset.i === i));
      root.addEventListener("pointerover", (event) => { const node = event.target.closest("[data-i]"); mark(node ? node.dataset.i : null); });
      root.addEventListener("pointerleave", () => mark(null));
      root.addEventListener("focusin", (event) => { const node = event.target.closest("[data-i]"); mark(node ? node.dataset.i : null); });
      root.addEventListener("focusout", () => mark(null));
      return root;
    }

    const root = el("div", { class: "stack" },
      picker.root,
      el("div", { class: "demo" },
        el("div", {}, view.root, layers.root,
          legend([[rgba(C.blue, 0.6), "c1"], [rgba(C.orange, 0.6), "c2"], [rgba(C.yellow, 0.7), "c1 next to c2"], [rgba(C.green, 0.6), "ground truth"]]),
          el("p", { class: "muted", text: `Maps are the CityPedia patch maps on a ${GRID} × ${GRID} grid. A patch is marked c1 next to c2 when it is c1 and a neighboring patch is c2.` })),
        el("div", {}, ranks, info)),
      overview());
    layers.select(state.layer, true);
    picker.select("0", true);
    setExample(examples[0]);
    return { root };
  }

  // ── Start ──────────────────────────────────────────────────────────
  host.replaceChildren(publicPanel().root);

  const panels = { lane: lanePanel(), park: parkPanel() };
  const tabs = buttonGroup(
    [{ id: "lane", label: "Car in a bus lane" }, { id: "park", label: "Street parking" }],
    "tab", (id) => nycHost.replaceChildren(panels[id].root), "aria-selected");
  document.getElementById("nyc-comp-tabs").replaceWith(Object.assign(tabs.root, { id: "nyc-comp-tabs" }));
  tabs.select("lane");

  CP.openComposite = function (kind, frameId) {
    tabs.select(kind);
    panels[kind].pick(frameId);
    document.getElementById("demo-nyc-composite").scrollIntoView({ behavior: "smooth" });
  };
})();
