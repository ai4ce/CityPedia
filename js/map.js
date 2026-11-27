/* Demo 1: NYC camera map. One layer per query on the stored codes. */
(function () {
  "use strict";
  const CP = window.CP;
  const { el, fmt, pct, ramp, rgba } = CP.ui;
  const C = CP.colors;
  const D = CP.nyc;
  if (!D) return;

  // ── Constants ──────────────────────────────────────────────────────
  const LAT0 = 40.72;
  const KX = Math.cos((LAT0 * Math.PI) / 180);
  const NEAR_LANE_M = 100;
  const HIT_RADIUS_PX = 12;
  const ZOOM_STEP = 1.5;
  const MAX_ZOOM = 60;
  const FIT_PAD = 0.08;
  const OTHER_BOROUGH_ALPHA = 0.22;
  const SHOTS = CP.nyc_frames;
  const SHOT_NOTE = {
    mta: "A human expert saw an MTA bus in this frame. The frame is from a random draw of day frames of the camera.",
    school: "A human expert confirmed a school bus in this frame. The frame is one of the 300 top frames of the school bus query.",
    lane: "A human expert saw a vehicle other than a bus in a bus lane in this frame. A matched frame is not a violation.",
    park: "A human expert saw the same car at the curbside in this frame and in the frame 15 minutes later.",
  };
  const NO_SHOT = "No frame of this camera has a human-validated match for this query.";
  const demoLane = new Map(D.lane_frames.map((f) => [f.id, f.id]));
  const demoPark = new Map(D.park_frames.map((f) => [`${f.camera} ${f.date} ${f.times[0]}`, f.id]));
  const maxTrips = Math.max(...D.routes.map((r) => r.trips));

  const LAYERS = [
    {
      id: "mta",
      note:
        "Each camera is colored by its share of day frames among the top 30,000 of the MTA bus query. The lines are MTA bus routes from the official GTFS feeds, darker where more weekday trips run. A share comes from the query ranking and is not judged presence. " +
        "A black ring marks a camera with a human-validated frame.",
      label: "MTA bus",
      value: (c) => c.mta,
      max: 0.12,
      ramp: C.blueRamp,
      legend: "Share of the camera's frames in the top 30,000",
    },
    {
      id: "school",
      note:
        "An orange ring marks a camera with frames among the 300 top school bus frames, larger for more frames. Small squares are public schools. " +
        "A black ring marks a camera with a human-validated frame.",
      label: "School bus",
      value: (c) => c.school,
      legend: "Frames among the 300 top school bus frames",
    },
    {
      id: "lane",
      note:
        "The query combines a car head with a bus-lane region, both read from the stored codes. A camera near a lane is colored by its share of frames among the top 30,000 of the query. The lines are the NYC DOT bus-lane layer. " +
        "A black ring marks a camera with a human-validated frame.",
      label: "Car in a bus lane",
      value: (c) => (c.lane_m !== undefined && c.lane_m <= NEAR_LANE_M ? c.lane : null),
      max: 0.08,
      ramp: C.orangeRamp,
      legend: "Share of the camera's frames in the top 30,000 (cameras within 100 m of a lane)",
    },
    {
      id: "park",
      note:
        "The rule looks for a car patch that keeps its appearance 15 minutes later. A camera is colored by the rate of frame pairs that pass the rule. A rate comes from the rule and is not judged presence. " +
        "A black ring marks a camera with a human-validated frame.",
      label: "Street parking",
      value: (c) => (c.park === undefined ? null : c.park),
      max: 1,
      ramp: C.greenRamp,
      legend: "Rate of frame pairs that pass the rule",
    },
  ];

  // ── State ──────────────────────────────────────────────────────────
  const canvas = document.getElementById("map");
  const ctx = canvas.getContext("2d");
  const tip = document.getElementById("map-tip");
  const ALL = "all";
  const state = { layer: LAYERS[0], borough: ALL, view: null, home: null, hover: null, selected: null, width: 0, height: 0, queued: false };

  // ── Geometry ───────────────────────────────────────────────────────
  function groupBy(list, key) {
    const out = new Map();
    for (const item of list) {
      const k = key(item);
      if (!out.has(k)) out.set(k, []);
      out.get(k).push(item);
    }
    return out;
  }

  const wx = (lon) => lon * KX;
  const wy = (lat) => -lat;
  const sx = (lon) => (wx(lon) - state.view.x) * state.view.k;
  const sy = (lat) => (wy(lat) - state.view.y) * state.view.k;

  function fitView() {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    const points = state.borough === ALL ? D.cameras.map((c) => [c.lon, c.lat]) : D.boroughs[state.borough].flat();
    for (const [lon, lat] of points) {
      x0 = Math.min(x0, wx(lon)); x1 = Math.max(x1, wx(lon));
      y0 = Math.min(y0, wy(lat)); y1 = Math.max(y1, wy(lat));
    }
    const pad = FIT_PAD;
    const k = Math.min(state.width / ((x1 - x0) * (1 + pad)), state.height / ((y1 - y0) * (1 + pad)));
    return { k, x: (x0 + x1) / 2 - state.width / (2 * k), y: (y0 + y1) / 2 - state.height / (2 * k) };
  }

  function zoomAt(px, py, factor) {
    const v = state.view;
    const k = Math.min(state.home.k * MAX_ZOOM, Math.max(state.home.k * 0.7, v.k * factor));
    state.view = { k, x: v.x + px / v.k - px / k, y: v.y + py / v.k - py / k };
    queue();
  }

  // ── Drawing ────────────────────────────────────────────────────────
  function path(points) {
    ctx.moveTo(sx(points[0][0]), sy(points[0][1]));
    for (let i = 1; i < points.length; i++) ctx.lineTo(sx(points[i][0]), sy(points[i][1]));
  }

  function drawBase() {
    ctx.strokeStyle = CP.theme.coast;
    ctx.lineWidth = 1;
    for (const [name, rings] of Object.entries(D.boroughs)) {
      ctx.beginPath();
      for (const ring of rings) { path(ring); ctx.closePath(); }
      ctx.fillStyle = inFocus(name) ? CP.theme.land : CP.theme.landDim;
      ctx.fill("evenodd");
      ctx.stroke();
    }
  }

  function drawLines() {
    const zoom = state.view.k / state.home.k;
    if (state.layer.id === "mta") {
      ctx.lineJoin = "round";
      for (const band of [0, 1, 2]) {
        ctx.beginPath();
        for (const route of D.routes) {
          const level = Math.min(2, Math.floor((3 * Math.sqrt(route.trips)) / Math.sqrt(maxTrips + 1)));
          if (level === band) path(route.pts);
        }
        ctx.strokeStyle = rgba(C.blueRamp[4], [0.13, 0.26, 0.45][band]);
        ctx.lineWidth = Math.min(3, 0.7 + 0.25 * zoom);
        ctx.stroke();
      }
    } else if (state.layer.id === "lane") {
      ctx.beginPath();
      for (const line of D.lanes) if (line.length > 1) path(line);
      ctx.strokeStyle = rgba(C.orange, 0.75);
      ctx.lineWidth = Math.min(4, 1 + 0.3 * zoom);
      ctx.stroke();
    } else if (state.layer.id === "school") {
      ctx.fillStyle = rgba(C.gray, 0.55);
      const s = Math.min(6, 2.2 + 0.25 * zoom);
      for (const [lon, lat] of D.schools) ctx.fillRect(sx(lon) - s / 2, sy(lat) - s / 2, s, s);
    }
  }

  function inFocus(borough) {
    return state.borough === ALL || state.borough === borough;
  }

  function shotsOf(camera) {
    return SHOTS ? SHOTS.layers[state.layer.id].cameras[camera.id] || [] : [];
  }

  function drawCameras() {
    const layer = state.layer;
    const zoom = state.view.k / state.home.k;
    const base = Math.min(8, 3 + 0.6 * Math.sqrt(zoom));
    const order = [...D.cameras].sort((a, b) => (layer.value(a) || 0) - (layer.value(b) || 0));
    for (const camera of order) {
      const x = sx(camera.lon);
      const y = sy(camera.lat);
      if (x < -20 || y < -20 || x > state.width + 20 || y > state.height + 20) continue;
      const value = layer.value(camera);
      ctx.globalAlpha = inFocus(camera.borough) ? 1 : OTHER_BOROUGH_ALPHA;
      ctx.beginPath();
      if (layer.id === "school") {
        ctx.arc(x, y, base * 0.55, 0, 2 * Math.PI);
        ctx.fillStyle = rgba(C.ink, 0.45);
        ctx.fill();
        if (value > 0) {
          ctx.beginPath();
          ctx.arc(x, y, base + 1.5 + 2.2 * Math.sqrt(value), 0, 2 * Math.PI);
          ctx.strokeStyle = C.orange;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      } else if (value === null || value === undefined) {
        ctx.arc(x, y, base * 0.5, 0, 2 * Math.PI);
        ctx.fillStyle = rgba(C.gray, 0.5);
        ctx.fill();
      } else if (value === 0) {
        ctx.arc(x, y, base * 0.6, 0, 2 * Math.PI);
        ctx.fillStyle = C.ink;
        ctx.fill();
      } else {
        ctx.arc(x, y, base, 0, 2 * Math.PI);
        ctx.fillStyle = ramp(layer.ramp, Math.sqrt(value / layer.max));
        ctx.fill();
        ctx.strokeStyle = CP.theme.dotEdge;
        ctx.lineWidth = 0.6;
        ctx.stroke();
      }
      if (shotsOf(camera).length) {
        ctx.beginPath();
        ctx.arc(x, y, base + 3, 0, 2 * Math.PI);
        ctx.strokeStyle = C.ink;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
    for (const [camera, color] of [[state.hover, C.ink], [state.selected, C.yellow]]) {
      if (!camera) continue;
      ctx.beginPath();
      ctx.arc(sx(camera.lon), sy(camera.lat), base + 6, 0, 2 * Math.PI);
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.stroke();
    }
  }

  function draw() {
    state.queued = false;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, state.width, state.height);
    drawBase();
    drawLines();
    drawCameras();
  }

  function queue() {
    if (state.queued) return;
    state.queued = true;
    requestAnimationFrame(draw);
  }

  function resize() {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width) return;
    const dpr = window.devicePixelRatio || 1;
    const first = !state.view;
    const atHome = first || (state.view.k === state.home.k && state.view.x === state.home.x && state.view.y === state.home.y);
    state.width = rect.width;
    state.height = rect.height;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    state.home = fitView();
    if (atHome) state.view = { ...state.home };
    queue();
  }

  // ── Side panel ─────────────────────────────────────────────────────
  function renderLegend() {
    const layer = state.layer;
    const host = document.getElementById("map-legend");
    host.replaceChildren(el("b", { text: layer.legend }));
    if (layer.ramp) {
      const stops = [0.05, 0.25, 0.5, 0.75, 1].map((t) => ramp(layer.ramp, Math.sqrt(t))).join(",");
      host.append(
        el("div", { class: "row" }, "low", el("span", { class: "ramp", style: `background:linear-gradient(90deg,${stops})` }), `${pct(layer.max, 0)}+`),
        el("div", { class: "row" }, dot(C.ink, 7), "none")
      );
    } else {
      host.append(el("div", { class: "row" }, dot("transparent", 12, C.orange), "camera with school bus frames"));
      host.append(el("div", { class: "row" }, dot(rgba(C.gray, 0.6), 6, null, true), "public school"));
    }
    if (layer.id === "mta") host.append(el("div", { class: "row" }, line(rgba(C.blueRamp[4], 0.5)), "MTA bus route"));
    if (layer.id === "lane") {
      host.append(el("div", { class: "row" }, line(C.orange), "NYC DOT bus lane"));
      host.append(el("div", { class: "row" }, dot(rgba(C.gray, 0.5), 6), "camera away from lanes"));
    }
    host.append(el("div", { class: "row" }, dot("transparent", 12, C.ink), "human-validated frame"));
  }

  function dot(fill, size, stroke, square) {
    const style = `width:${size}px;height:${size}px;background:${fill};border-radius:${square ? 0 : 50}%;` + (stroke ? `border:2px solid ${stroke}` : "");
    return el("span", { class: "sw" }, el("span", { style: `display:block;${style}` }));
  }

  function line(color) {
    return el("span", { class: "sw" }, el("span", { style: `display:block;width:22px;border-top:3px solid ${color}` }));
  }

  function renderNote() {
    document.getElementById("map-note").textContent = state.layer.note;
  }

  function row(label, value) {
    return [el("dt", { text: label }), el("dd", { text: value })];
  }

  // One frame of a sheet (img/nyc/cams), shown through its place in the sheet.
  function shot(layer, [index, date, time, ref], camera) {
    const cell = index % SHOTS.per_sheet;
    const sheet = SHOTS.layers[layer].sheets[Math.floor(index / SHOTS.per_sheet)];
    const col = cell % SHOTS.cols, rowIndex = Math.floor(cell / SHOTS.cols);
    const x = (col / (SHOTS.cols - 1)) * 100, y = sheet.rows > 1 ? (rowIndex / (sheet.rows - 1)) * 100 : 0;
    const style = `background-image:url(${sheet.img});background-size:${SHOTS.cols * 100}% ${sheet.rows * 100}%;background-position:${x}% ${y}%`;
    const demo = layer === "lane" ? demoLane.get(ref) : layer === "park" ? demoPark.get(`${camera} ${date} ${time}`) : null;
    const kind = layer === "lane" ? "lane" : "park";
    const open = demo && CP.openComposite
      ? { class: "shot open", role: "button", tabindex: "0", title: "Open in the composite query demo", onclick: () => CP.openComposite(kind, demo) }
      : { class: "shot" };
    return el("figure", open,
      el("div", { class: "pic", style, role: "img", "aria-label": `Camera ${camera}, ${date} ${time}` }),
      el("figcaption", { text: `${date} ${time}` }));
  }

  function cameraShots(c) {
    const layer = state.layer;
    const frames = shotsOf(c).flat();
    if (!frames.length) return [el("p", { class: "muted", text: NO_SHOT })];
    return [el("h4", { text: `Human-validated frame, ${layer.label}` }),
      el("div", { class: "shots" }, shot(layer.id, frames[0], c.id)),
      el("p", { class: "muted", text: SHOT_NOTE[layer.id] })];
  }

  const INFO = {
    mta: (c) => (c.mta === undefined ? [] : [row("MTA bus share", pct(c.mta, 1)), row("Distance to a bus route", `${fmt(c.route_m, 0)} m`)]),
    school: (c) => (c.school === undefined ? [] : [row("School bus frames in the top 300", String(c.school))]),
    lane: (c) => (c.lane === undefined ? [] : [row("Bus-lane query share", pct(c.lane, 1)), row("Distance to a bus lane", `${fmt(c.lane_m, 0)} m`)]),
    park: (c) => (c.park === undefined ? [] : [row("Parking rule rate", pct(c.park, 1))]),
  };

  function renderCamera() {
    const host = document.getElementById("map-camera");
    const c = state.selected;
    if (!c) {
      host.replaceChildren(el("h3", { text: "Select a camera" }),
        el("p", { class: "muted", text: "Select a dot on the map. A camera with a black ring has frames that a human expert validated for the query." }));
      return;
    }
    const rows = [row("Borough", c.borough)];
    if (c.frames !== undefined) rows.push(row("Day frames", fmt(c.frames, 0)));
    rows.push(...INFO[state.layer.id](c));
    host.replaceChildren(el("h3", { text: `Camera ${c.id}` }), el("dl", { class: "kv" }, rows), ...cameraShots(c));
  }

  function setLayer(id) {
    state.layer = LAYERS.find((l) => l.id === id);
    renderNote();
    renderLegend();
    renderCamera();
    queue();
  }

  // ── Interaction ────────────────────────────────────────────────────
  function nearest(px, py) {
    let best = null, bestD = HIT_RADIUS_PX * HIT_RADIUS_PX;
    for (const camera of D.cameras) {
      const dx = sx(camera.lon) - px, dy = sy(camera.lat) - py;
      const d = dx * dx + dy * dy;
      if (d < bestD) { best = camera; bestD = d; }
    }
    return best;
  }

  function tipText(camera) {
    const layer = state.layer;
    const value = layer.value(camera);
    if (layer.id === "school") return `Camera ${camera.id}: ${value || 0} school bus frames`;
    if (value === null || value === undefined) return `Camera ${camera.id}: not in this layer`;
    return `Camera ${camera.id}: ${pct(value, 1)}`;
  }

  let drag = null;
  canvas.addEventListener("pointerdown", (event) => {
    drag = { x: event.offsetX, y: event.offsetY, moved: false };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (drag) {
      const dx = event.offsetX - drag.x, dy = event.offsetY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      if (drag.moved) {
        state.view = { ...state.view, x: state.view.x - dx / state.view.k, y: state.view.y - dy / state.view.k };
        drag.x = event.offsetX; drag.y = event.offsetY;
        canvas.classList.add("drag");
        tip.hidden = true;
        queue();
      }
      return;
    }
    const camera = nearest(event.offsetX, event.offsetY);
    if (camera !== state.hover) { state.hover = camera; queue(); }
    tip.hidden = !camera;
    if (camera) {
      tip.textContent = tipText(camera);
      tip.style.left = `${event.offsetX}px`;
      tip.style.top = `${event.offsetY}px`;
    }
  });
  canvas.addEventListener("pointerup", (event) => {
    if (drag && !drag.moved) {
      state.selected = nearest(event.offsetX, event.offsetY);
      renderCamera();
      queue();
    }
    drag = null;
    canvas.classList.remove("drag");
  });
  canvas.addEventListener("pointerleave", () => { state.hover = null; tip.hidden = true; queue(); });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    zoomAt(event.offsetX, event.offsetY, Math.exp(-event.deltaY * 0.0015));
  }, { passive: false });
  document.getElementById("map-in").addEventListener("click", () => zoomAt(state.width / 2, state.height / 2, ZOOM_STEP));
  document.getElementById("map-out").addEventListener("click", () => zoomAt(state.width / 2, state.height / 2, 1 / ZOOM_STEP));
  document.getElementById("map-reset").addEventListener("click", () => { state.view = { ...state.home }; queue(); });

  // ── Start ──────────────────────────────────────────────────────────
  const tabs = CP.ui.buttonGroup(LAYERS.map((l) => ({ id: l.id, label: l.label })), "tab", setLayer, "aria-selected");
  document.getElementById("map-tabs").replaceWith(Object.assign(tabs.root, { id: "map-tabs" }));
  const boroughs = CP.ui.buttonGroup(
    [{ id: ALL, label: "All boroughs" }, ...Object.keys(D.boroughs).map((name) => ({ id: name, label: name }))],
    "chip",
    (id) => {
      state.borough = id;
      state.home = fitView();
      state.view = { ...state.home };
      queue();
    });
  document.getElementById("map-boroughs").replaceWith(Object.assign(boroughs.root, { id: "map-boroughs" }));
  boroughs.select(ALL, true);
  new ResizeObserver(resize).observe(canvas);
  resize();
  tabs.select("mta");
  renderCamera();

  CP.map = { state, setLayer: (id) => tabs.select(id) };
})();
