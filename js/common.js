/* Shared helpers for the CityPedia project page. */
(function () {
  "use strict";
  const CP = (window.CP = window.CP || {});
  const GRID = 16;

  /** Create an element. `attrs` may hold `class`, `text`, `html`, `on<event>` and plain attributes. */
  function el(tag, attrs, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key === "html") node.innerHTML = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value);
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false) continue;
      node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    }
    return node;
  }

  function fmt(value, digits) {
    return Number(value).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }

  function pct(value, digits) {
    return fmt(100 * value, digits === undefined ? 1 : digits) + "%";
  }

  function hexToRgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function rgba(hex, alpha) {
    const [r, g, b] = hexToRgb(hex);
    return `rgba(${r},${g},${b},${alpha})`;
  }

  /** Linear ramp between hex colors, t in [0, 1]. */
  function ramp(stops, t) {
    const x = Math.min(1, Math.max(0, t)) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(x));
    const a = hexToRgb(stops[i]);
    const b = hexToRgb(stops[i + 1]);
    const f = x - i;
    return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
  }

  /** Build a row of exclusive buttons. `items` = [{id, label}]. Returns {root, select}. */
  function buttonGroup(items, className, onSelect, attr) {
    const state = attr || "aria-pressed";
    const root = el("div", { class: className === "tab" ? "tabs" : "layerbar" });
    const buttons = new Map();
    function select(id, silent) {
      for (const [key, button] of buttons) button.setAttribute(state, String(key === id));
      if (!silent) onSelect(id);
    }
    for (const item of items) {
      const button = el("button", { class: className, type: "button", html: item.label, onclick: () => select(item.id) });
      buttons.set(item.id, button);
      root.append(button);
    }
    return { root, select };
  }

  /**
   * Image with a canvas on top. The canvas has the pixel size of the image.
   * `paint(ctx, width, height)` draws the overlay.
   */
  function viewer() {
    const img = el("img", { alt: "" });
    const canvas = el("canvas");
    const root = el("div", { class: "viewer" }, img, canvas);
    let painter = null;
    function repaint() {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (painter) painter(ctx, canvas.width, canvas.height);
    }
    return {
      root,
      canvas,
      show(src, size, alt) {
        canvas.width = size[0];
        canvas.height = size[1];
        img.src = src;
        img.alt = alt || "";
        repaint();
      },
      paint(fn) {
        painter = fn;
        repaint();
      },
    };
  }

  /** Fill grid cells inside `box` = [x0, y0, x1, y1]. `color(row, col)` returns a CSS color or null. */
  function fillCells(ctx, box, color) {
    const edge = (start, end, i) => Math.round(start + ((end - start) * i) / GRID);
    for (let r = 0; r < GRID; r++) {
      for (let c = 0; c < GRID; c++) {
        const fill = color(r, c);
        if (!fill) continue;
        const x = edge(box[0], box[2], c);
        const y = edge(box[1], box[3], r);
        ctx.fillStyle = fill;
        ctx.fillRect(x, y, edge(box[0], box[2], c + 1) - x, edge(box[1], box[3], r + 1) - y);
      }
    }
  }

  function outlineCell(ctx, box, row, col, color) {
    const cw = (box[2] - box[0]) / GRID;
    const chh = (box[3] - box[1]) / GRID;
    ctx.lineWidth = Math.max(2, (box[2] - box[0]) / 180);
    ctx.strokeStyle = "#fff";
    ctx.strokeRect(box[0] + col * cw - 1, box[1] + row * chh - 1, cw + 2, chh + 2);
    ctx.strokeStyle = color;
    ctx.strokeRect(box[0] + col * cw + 1, box[1] + row * chh + 1, cw - 2, chh - 2);
  }

  /** Read one grid cell. Rows are arrays of numbers or strings of digits. */
  function cell(grid, row, col) {
    return Number(grid[row][col]);
  }

  function sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }

  CP.ui = { GRID, el, fmt, pct, rgba, ramp, buttonGroup, viewer, fillCells, outlineCell, cell, sigmoid };
  CP.colors = {
    blue: "#1D74AE",
    blueRamp: ["#D4EBFF", "#95C3E9", "#5E9CCC", "#1D74AE", "#00456F"],
    orange: "#DF6A2E",
    orangeRamp: ["#FDE3D3", "#FBA47C", "#DF6A2E", "#AB4708", "#6E2C02"],
    green: "#1E9C6D",
    greenRamp: ["#C7F2DB", "#7DC7A2", "#1E9C6D", "#00734E", "#004C32"],
    yellow: "#F9BF00",
    gray: "#8A8B8F",
    ink: "#1B1F24",
  };

  // Colors the scripts draw with on canvas and in SVG, where CSS tokens do not reach.
  // A page may set window.CP_THEME before this file to draw on a dark ground.
  CP.theme = Object.assign(
    { dark: false, land: "#fffdf8", landDim: "#f1ede2", coast: "#cfc8b6", grid: "#e7e1d2", axis: "#7b766a", dotEdge: "rgba(0,0,0,0.35)", pin: "#ffffff" },
    window.CP_THEME || {}
  );
  if (CP.theme.dark) {
    // On a dark ground a larger value reads as a lighter mark, so the ramps run the other way.
    for (const key of ["blueRamp", "orangeRamp", "greenRamp"]) CP.colors[key] = CP.colors[key].slice().reverse();
    CP.colors.ink = "#E8ECF2";
  }
})();
