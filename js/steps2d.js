/* The three "How it works" figures, drawn flat on a canvas, on the paper's own data (data/steps.js):
   the k = 32 SAE codes of TSP6K images and the car heads fit on B = 10 exemplars without and with
   the graph term. Nothing is fit in the page.
   Step 1: several images and the atoms they share; pick an atom or a patch.
   Step 2: exemplars with masks, the atoms of the head by weight, and a test image; a slider reads the first n atoms.
   Step 3: the co-occurrence graph as a ball of atom thumbnails that turns, and a test image. */
(function () {
  "use strict";
  const D = (window.CP || {}).steps;
  const stages = document.querySelectorAll(".stage");
  if (!D || !stages.length) return;   // the panels then keep their text only

  // ── Constants ──
  const C = window.CP.colors;
  const { rgba } = window.CP.ui;
  const GRID = 16, PATCHES = GRID * GRID;
  const EASE = 0.18;           // share of the remaining way a value moves per frame
  const AUTOPLAY_MS = 1300;
  const NARROW = 640;          // below this canvas width the parts stack
  const GAP = 28;
  const LABEL_H = 24;
  const HOLD_MS = 8000;        // after a pick by the reader the figure waits this long before it moves on by itself
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const css = getComputedStyle(document.documentElement);
  const token = (name) => css.getPropertyValue(name).trim();
  const INK = token("--ink"), INK_2 = token("--ink-2"), IDLE = token("--raised-2");
  const MONO = `500 12px ${token("--mono")}`;
  const MONO_STRONG = `600 13px ${token("--mono")}`;
  /** The background of the panel that holds a figure, as a hex colour: what fades away fades to this. */
  function groundOf(host) {
    const probe = document.createElement("canvas").getContext("2d");
    probe.fillStyle = token("--surface");
    probe.fillRect(0, 0, 1, 1);
    probe.fillStyle = getComputedStyle(host.closest(".steppanel") || document.body).backgroundColor;
    probe.fillRect(0, 0, 1, 1);
    const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
    return "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("");
  }
  const number = (n) => n.toLocaleString("en-US");
  const percent = (share) => Math.round(share * 100) + "%";

  // ── Helpers ──
  function picture(row, onLoad) {
    const image = new Image();
    image.onload = onLoad;
    image.src = row.img;
    return { image, ratio: row.size[1] / row.size[0] };
  }

  /** Mixes two #rrggbb colors. */
  function mix(from, to, share) {
    const a = parseInt(from.slice(1), 16), b = parseInt(to.slice(1), 16);
    const channel = (shift) => Math.round(((a >> shift) & 255) + ((((b >> shift) & 255) - ((a >> shift) & 255)) * share));
    return `rgb(${channel(16)},${channel(8)},${channel(0)})`;
  }

  /** A value per item that moves toward its target a little every frame. */
  function eased(count) {
    const value = new Float32Array(count), target = new Float32Array(count);
    function step() {
      let moved = false;
      for (let i = 0; i < count; i++) {
        const gap = target[i] - value[i];
        if (Math.abs(gap) > 0.003) { value[i] += gap * (calm ? 1 : EASE); moved = true; } else value[i] = target[i];
      }
      return moved;
    }
    return { value, target, step };
  }

  /** One figure: a canvas that fills its panel's width, redrawn while something moves. */
  function makeStage(host, layout, draw) {
    const canvas = host.querySelector("canvas");
    const ctx = canvas.getContext("2d");
    const stage = { host, canvas, width: 0, rects: {}, dirty: true, onFrame: null };
    function resize() {
      const width = host.clientWidth;
      if (!width) return;
      const { height, rects } = layout(width);
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      canvas.style.height = height + "px";
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      Object.assign(stage, { width, height, rects, dirty: true });
    }
    new ResizeObserver(resize).observe(host);
    let onScreen = false;
    new IntersectionObserver((entries) => { onScreen = entries[0].isIntersecting; }).observe(host);
    function frame(time) {
      requestAnimationFrame(frame);
      if (!onScreen || !stage.width) return;   // a hidden or off-screen panel draws nothing
      const moved = stage.onFrame ? stage.onFrame(time) : false;
      if (!moved && !stage.dirty) return;
      ctx.clearRect(0, 0, stage.width, stage.height);
      draw(ctx, stage.rects);
      stage.dirty = false;
    }
    requestAnimationFrame(frame);
    stage.point = (event) => {
      const box = canvas.getBoundingClientRect();
      return [event.clientX - box.left, event.clientY - box.top];
    };
    return stage;
  }

  const inside = ([x, y], r) => x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
  const patchAt = ([x, y], r) => Math.min(GRID - 1, Math.floor(((y - r.y) / r.h) * GRID)) * GRID + Math.min(GRID - 1, Math.floor(((x - r.x) / r.w) * GRID));
  const patchRect = (patch, r) => [r.x + ((patch % GRID) * r.w) / GRID, r.y + (Math.floor(patch / GRID) * r.h) / GRID, r.w / GRID, r.h / GRID];

  /** Places parts side by side, or one under the other on a narrow canvas. Each part is [name, width share, height / width, cap]. */
  function arrange(width, parts, gap = GAP) {
    const rects = {};
    if (width < NARROW) {
      let y = 0;
      for (const [name, , ratio, cap] of parts) {
        const w = Math.min(width, cap || width), h = w * ratio;
        rects[name] = { x: (width - w) / 2, y: y + LABEL_H, w, h };
        y += LABEL_H + h + gap;
      }
      return { height: y - gap + 4, rects };
    }
    const free = width - gap * (parts.length - 1);
    const total = parts.reduce((sum, part) => sum + part[1], 0);
    const sized = parts.map(([name, share, ratio]) => ({ name, w: (free * share) / total, h: ((free * share) / total) * ratio }));
    const tallest = Math.max(...sized.map((s) => s.h));
    let x = 0;
    for (const s of sized) { rects[s.name] = { x, y: LABEL_H + (tallest - s.h) / 2, w: s.w, h: s.h }; x += s.w + gap; }
    return { height: LABEL_H + tallest + 4, rects };
  }

  function label(ctx, text, r) {
    ctx.font = MONO;
    ctx.fillStyle = INK_2;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(text, r.x + r.w / 2, r.y - 8);
  }

  function drawImage(ctx, pic, r) {
    if (pic.image.complete && pic.image.naturalWidth) ctx.drawImage(pic.image, r.x, r.y, r.w, r.h);
    else { ctx.fillStyle = IDLE; ctx.fillRect(r.x, r.y, r.w, r.h); }
    ctx.strokeStyle = "rgba(255,255,255,0.3)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 1; i < GRID; i++) {
      const x = Math.round(r.x + (r.w * i) / GRID) + 0.5, y = Math.round(r.y + (r.h * i) / GRID) + 0.5;
      ctx.moveTo(x, r.y); ctx.lineTo(x, r.y + r.h); ctx.moveTo(r.x, y); ctx.lineTo(r.x + r.w, y);
    }
    ctx.stroke();
  }

  /** The outline of a mask on an n x n grid of cells: the edges between a cell inside the mask and a neighbour outside it. */
  function drawMask(ctx, cells, n, r, width = 2) {
    const edges = new Path2D(), w = r.w / n, h = r.h / n;
    for (let i = 0; i < n * n; i++) {
      if (!cells[i]) continue;
      const col = i % n, row = (i - col) / n, x = r.x + col * w, y = r.y + row * h;
      if (row === 0 || !cells[i - n]) { edges.moveTo(x, y); edges.lineTo(x + w, y); }
      if (row === n - 1 || !cells[i + n]) { edges.moveTo(x, y + h); edges.lineTo(x + w, y + h); }
      if (col === 0 || !cells[i - 1]) { edges.moveTo(x, y); edges.lineTo(x, y + h); }
      if (col === n - 1 || !cells[i + 1]) { edges.moveTo(x + w, y); edges.lineTo(x + w, y + h); }
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.strokeStyle = rgba(C.ink, 0.4); ctx.lineWidth = width + 1.5; ctx.stroke(edges);
    ctx.strokeStyle = C.orange; ctx.lineWidth = width; ctx.stroke(edges);
    ctx.restore();
  }

  /** Bits of a base64 string, one per cell. */
  function bits(text, count) {
    const bytes = atob(text), cells = new Uint8Array(count);
    for (let i = 0; i < count; i++) cells[i] = (bytes.charCodeAt(i >> 3) >> (7 - (i & 7))) & 1;
    return cells;
  }

  /** An arrow from one point to another, with a word next to its middle. */
  function drawArrow(ctx, [x0, y0], [x1, y1], word) {
    // A filled arrow: the shaft grows from a thin tail into a head with swept barbs.
    const TAIL = 1.5, NECK = 7, HEAD_W = 22, HEAD_L = 18, SWEEP = 5;
    const length = Math.hypot(x1 - x0, y1 - y0), ux = (x1 - x0) / length, uy = (y1 - y0) / length, nx = -uy, ny = ux;
    const at = (along, across) => [x0 + ux * along + nx * across, y0 + uy * along + ny * across];
    const neck = length - HEAD_L;
    const outline = [at(0, TAIL / 2), at(neck, NECK / 2), at(neck - SWEEP, HEAD_W / 2), at(length, 0),
      at(neck - SWEEP, -HEAD_W / 2), at(neck, -NECK / 2), at(0, -TAIL / 2)];
    ctx.fillStyle = INK_2;
    ctx.beginPath();
    outline.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath(); ctx.fill();
    const down = Math.abs(y1 - y0) > Math.abs(x1 - x0);
    ctx.font = MONO_STRONG; ctx.textBaseline = down ? "middle" : "alphabetic"; ctx.textAlign = down ? "left" : "center";
    ctx.fillText(word, down ? x0 + HEAD_W / 2 + 6 : (x0 + x1) / 2, down ? (y0 + y1) / 2 : y0 - HEAD_W / 2 - 4);
  }

  function drawPick(ctx, patch, r) {
    const [x, y, w, h] = patchRect(patch, r);
    ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
    ctx.strokeStyle = C.yellow; ctx.lineWidth = 1; ctx.strokeRect(x + 1.5, y + 1.5, w - 3, h - 3);
  }

  const readout = (host, html) => { host.querySelector(".stageread").innerHTML = html; };

  // ── Step 1: several images and the atoms they share ──
  // Pick an atom: the patches of every image where it is active light up. Pick a patch: its atoms light up.
  function stepOne(host) {
    const GROUND = groundOf(host);
    const S = D.shared;
    const COLS = 3, ROWS = Math.ceil(S.images.length / COLS), INNER = 6;
    const pics = S.images.map((image) => picture({ img: image.img, size: [1, 1] }, () => { stage.dirty = true; }));
    const sheet = picture({ img: S.sheet.img, size: [1, 1] }, () => { stage.dirty = true; });
    const tilesPerRow = S.sheet.columns, tileRows = Math.ceil(S.atoms.length / tilesPerRow);
    // For every image and patch: the shown atoms that are active there, as [slot, value].
    const onPatch = S.images.map((image) => {
      const list = Array.from({ length: PATCHES }, () => []);
      image.hits.forEach(([patches, values], slot) => patches.forEach((patch, i) => list[patch].push([slot, values[i]])));
      return list;
    });
    const peak = S.atoms.map((atom, slot) => Math.max(...S.images.map((image) => Math.max(0, ...image.hits[slot][1]))));
    let pick = { kind: "atom", slot: 0 }, held = false, last = 0;
    const lit = eased(S.images.length * PATCHES), tileLit = eased(S.atoms.length);

    const imageRect = (i, r) => {
      const side = (r.w - INNER * (COLS - 1)) / COLS;
      return { x: r.x + (i % COLS) * (side + INNER), y: r.y + Math.floor(i / COLS) * (side + INNER), w: side, h: side };
    };
    const tileRect = (slot, r) => {
      const side = r.w / tilesPerRow;
      return { x: r.x + (slot % tilesPerRow) * side, y: r.y + Math.floor(slot / tilesPerRow) * side, w: side, h: side };
    };
    const stage = makeStage(host,
      (width) => arrange(width, [["images", COLS, (ROWS / COLS)], ["atoms", ROWS * (tilesPerRow / tileRows), 1]]),
      (ctx, r) => {
        label(ctx, `${S.images.length} test images`, r.images);
        label(ctx, `${S.atoms.length} shared atoms`, r.atoms);
        S.images.forEach((image, i) => {
          const box = imageRect(i, r.images);
          drawImage(ctx, pics[i], box);
          for (let p = 0; p < PATCHES; p++) {
            const v = lit.value[i * PATCHES + p];
            if (v < 0.02) continue;
            const [x, y, w, h] = patchRect(p, box);
            ctx.fillStyle = rgba(C.blue, 0.25 + 0.6 * v);
            ctx.fillRect(x, y, w, h);
          }
          if (pick.kind === "patch" && pick.image === i) drawPick(ctx, pick.patch, box);
        });
        const source = S.sheet.tile;
        S.atoms.forEach((atom, slot) => {
          const box = tileRect(slot, r.atoms);
          if (sheet.image.complete && sheet.image.naturalWidth) {
            ctx.drawImage(sheet.image, (slot % tilesPerRow) * source, Math.floor(slot / tilesPerRow) * source, source, source, box.x + 1, box.y + 1, box.w - 2, box.h - 2);
          }
          const v = tileLit.value[slot];
          // Atoms that are not picked fade back; with a patch picked they fade further, so its few atoms stand out.
          if (v < 0.98) { ctx.fillStyle = rgba(GROUND, (pick.kind === "patch" ? 0.84 : 0.4) * (1 - v)); ctx.fillRect(box.x, box.y, box.w, box.h); }
          if (v > 0.05) { ctx.strokeStyle = rgba(C.blue, v); ctx.lineWidth = 3; ctx.strokeRect(box.x + 1.5, box.y + 1.5, box.w - 3, box.h - 3); }
        });
      });

    function show() {
      if (pick.kind === "atom") {
        let patches = 0, inImages = 0;
        S.images.forEach((image, i) => {
          for (let p = 0; p < PATCHES; p++) lit.target[i * PATCHES + p] = 0;
          const [where, values] = image.hits[pick.slot];
          where.forEach((patch, n) => { lit.target[i * PATCHES + patch] = Math.sqrt(values[n] / peak[pick.slot]); });
          patches += where.length;
          if (where.length) inImages++;
        });
        S.atoms.forEach((atom, slot) => { tileLit.target[slot] = slot === pick.slot ? 1 : 0; });
        readout(host, `Atom <b>#${S.atoms[pick.slot]}</b>: active on <b>${patches}</b> patches in <b>${inImages}</b> of ${S.images.length} images`);
      } else {
        const here = onPatch[pick.image][pick.patch];
        lit.target.fill(0);
        tileLit.target.fill(0);
        const top = Math.max(0.0001, ...here.map(([, value]) => value));
        here.forEach(([slot, value]) => { tileLit.target[slot] = 0.7 + 0.3 * (value / top); });
        readout(host, `Patch <b>${pick.patch + 1}</b>, image ${pick.image + 1}: <b>${here.length}</b> of its ${S.k} atoms are shown here`);
      }
      stage.dirty = true;
    }
    function pickAt(event) {
      const point = stage.point(event);
      const before = JSON.stringify(pick);
      held = true;
      if (inside(point, stage.rects.atoms)) {
        const r = stage.rects.atoms, side = r.w / tilesPerRow;
        const slot = Math.floor((point[1] - r.y) / side) * tilesPerRow + Math.floor((point[0] - r.x) / side);
        if (slot >= 0 && slot < S.atoms.length) pick = { kind: "atom", slot };
      } else {
        const i = S.images.findIndex((image, n) => inside(point, imageRect(n, stage.rects.images)));
        if (i >= 0) pick = { kind: "patch", image: i, patch: patchAt(point, imageRect(i, stage.rects.images)) };
        else held = false;
      }
      if (held) last = performance.now() + HOLD_MS;   // a pick by hand stays for a while, also after a tap
      if (JSON.stringify(pick) !== before) show();
    }
    stage.canvas.addEventListener("pointermove", pickAt);
    stage.canvas.addEventListener("pointerdown", pickAt);   // a tap picks as well
    stage.canvas.addEventListener("pointerleave", () => { held = false; });
    stage.onFrame = (time) => {
      if (!calm && !held && time - last > AUTOPLAY_MS * 2) {   // with no pointer on the figure it walks through the atoms
        last = time;
        pick = { kind: "atom", slot: Math.floor(S.atoms.length * (((time / (AUTOPLAY_MS * 2)) * 0.6180339) % 1)) };
        show();
      }
      const a = lit.step(), b = tileLit.step();
      return a || b;
    };
    show();
  }

  // ── Step 2: from masks to a head ──
  // Left: exemplars with their masks. Middle: the atoms of the head, largest weight first. Right: a test image.
  // A slider reads the head with its first n atoms only. Picking an atom shows where that one atom is active.
  function stepTwo(host) {
    const GROUND = groundOf(host);
    const A = D.acquire;
    const COLS = 3, ROWS = Math.ceil(A.exemplars.length / COLS), INNER = 6;
    // The grid shows full rows only: the atoms of smallest weight that would start a short last row are left out.
    const TOTAL = A.atoms.length, TILE_COLS = Math.ceil(Math.sqrt(TOTAL));
    const ATOMS = A.atoms.slice(0, TOTAL - (TOTAL % TILE_COLS)), TILE_ROWS = ATOMS.length / TILE_COLS;
    const PG = A.pixel_grid, FLOW_GAP = 76;
    const outline = (item) => bits(item.pixels, PG * PG);
    const views = A.exemplars.map((e) => ({ data: e, truth: e.mask, share: e.share, pixels: outline(e) })).concat([{ data: A.test, truth: A.test.truth, pixels: outline(A.test) }]);
    const pics = views.map((view) => picture({ img: view.data.img, size: [1, 1] }, () => { stage.dirty = true; }));
    const sheet = picture({ img: A.sheet.img, size: [1, 1] }, () => { stage.dirty = true; });
    const slider = host.querySelector('input[type="range"]');
    slider.max = ATOMS.length;
    slider.value = ATOMS.length;
    const lit = eased(views.length * PATCHES), tileLit = eased(ATOMS.length);
    const topWeight = Math.abs(A.weights[0]);
    let count = ATOMS.length, pick = -1;

    const viewRect = (i, r) => {
      if (i === views.length - 1) return r.test;
      const side = (r.exemplars.w - INNER * (COLS - 1)) / COLS;
      return { x: r.exemplars.x + (i % COLS) * (side + INNER), y: r.exemplars.y + Math.floor(i / COLS) * (side + INNER), w: side, h: side };
    };
    const tileRect = (slot, r) => {
      const side = r.w / TILE_COLS;
      return { x: r.x + (slot % TILE_COLS) * side, y: r.y + Math.floor(slot / TILE_COLS) * side, w: side, h: side };
    };
    /** Patches the head marks when it reads only its first `n` atoms (probability >= 0.5). */
    function marked(view, n) {
      const scoreOf = new Float32Array(PATCHES).fill(A.bias);
      for (let slot = 0; slot < n; slot++) {
        const [where, values] = view.data.hits[slot];
        for (let i = 0; i < where.length; i++) scoreOf[where[i]] += A.weights[slot] * values[i];
      }
      return scoreOf.map((s) => (s >= 0 ? 1 : 0));
    }

    const stage = makeStage(host,
      (width) => arrange(width, [["exemplars", COLS, ROWS / COLS], ["atoms", ROWS * (TILE_COLS / TILE_ROWS), TILE_ROWS / TILE_COLS], ["test", ROWS, 1]], FLOW_GAP),
      (ctx, r) => {
        label(ctx, `${A.exemplars.length} of the ${A.exemplars_total} exemplars, with masks`, r.exemplars);
        // The direction of the step: exemplars, then the head, then an image the head has not seen.
        [[r.exemplars, r.atoms, "fit"], [r.atoms, r.test, "read"]].forEach(([from, to, word]) => {
          if (to.x > from.x + from.w) {
            const y = Math.max(r.exemplars.y + r.exemplars.h, r.test.y + r.test.h) / 2 + LABEL_H / 2;
            drawArrow(ctx, [from.x + from.w + 8, y], [to.x - 8, y], word);
          } else {
            const x = from.x + from.w / 2;
            drawArrow(ctx, [x, from.y + from.h + 8], [x, to.y - LABEL_H - 6], word);
          }
        });
        label(ctx, ATOMS.length === TOTAL ? `${TOTAL} atoms of the head, by weight` : `Top ${ATOMS.length} of the ${TOTAL} atoms of the head, by weight`, r.atoms);
        label(ctx, "Test image", r.test);
        views.forEach((view, i) => {
          const box = viewRect(i, r);
          drawImage(ctx, pics[i], box);
          for (let p = 0; p < PATCHES; p++) {
            const [x, y, w, h] = patchRect(p, box);
            const v = lit.value[i * PATCHES + p];
            // An exemplar shows what the head is fit to: the share of every patch that the mask covers.
            if (view.share && pick < 0 && view.share[p] > 0) { ctx.fillStyle = rgba(C.orange, 0.1 + 0.5 * (view.share[p] / 100)); ctx.fillRect(x, y, w, h); }
            if (v > 0.02) { ctx.fillStyle = rgba(C.blue, 0.2 + 0.55 * v); ctx.fillRect(x, y, w, h); }
          }
          drawMask(ctx, view.pixels, PG, box, view.share ? 1.5 : 2);
        });
        const source = A.sheet.tile;
        ATOMS.forEach((atom, slot) => {
          const box = tileRect(slot, r.atoms);
          if (sheet.image.complete && sheet.image.naturalWidth) {
            ctx.drawImage(sheet.image, (slot % A.sheet.columns) * source, Math.floor(slot / A.sheet.columns) * source, source, source, box.x + 1, box.y + 1, box.w - 2, box.h - 2);
          }
          // A bar along the bottom of the tile gives the weight of the atom.
          ctx.fillStyle = rgba(C.ink, 0.55);
          ctx.fillRect(box.x + 1, box.y + box.h - 5, box.w - 2, 4);
          ctx.fillStyle = C.yellow;
          ctx.fillRect(box.x + 1, box.y + box.h - 5, (box.w - 2) * (Math.abs(A.weights[slot]) / topWeight), 4);
          const v = tileLit.value[slot];
          if (v < 0.98) { ctx.fillStyle = rgba(GROUND, 0.84 * (1 - v)); ctx.fillRect(box.x, box.y, box.w, box.h); }
          if (slot === pick) { ctx.strokeStyle = C.blue; ctx.lineWidth = 3; ctx.strokeRect(box.x + 1.5, box.y + 1.5, box.w - 3, box.h - 3); }
        });
      });

    function show() {
      const test = views[views.length - 1];
      if (pick >= 0) {   // one atom: where it is active, in every image
        let inMask = 0, total = 0;
        views.forEach((view, i) => {
          for (let p = 0; p < PATCHES; p++) lit.target[i * PATCHES + p] = 0;
          const [where] = view.data.hits[pick];
          where.forEach((patch) => { lit.target[i * PATCHES + patch] = 1; });
          if (view !== test) { total += view.truth.reduce((n, t) => n + t, 0); inMask += where.filter((patch) => view.truth[patch]).length; }
        });
        ATOMS.forEach((atom, slot) => { tileLit.target[slot] = slot === pick ? 1 : 0.35; });
        readout(host, `Atom <b>#${ATOMS[pick]}</b>, weight ${A.weights[pick].toFixed(1)}: active on <b>${percent(inMask / total)}</b> of the masked patches of these exemplars`);
      } else {           // the head with its first `count` atoms
        views.forEach((view, i) => { const on = view === test ? marked(view, count) : null; for (let p = 0; p < PATCHES; p++) lit.target[i * PATCHES + p] = on ? on[p] : 0; });
        ATOMS.forEach((atom, slot) => { tileLit.target[slot] = slot < count ? 1 : 0; });
        const on = marked(test, count);
        let hit = 0, all = 0, truth = 0;
        for (let p = 0; p < PATCHES; p++) { all += on[p]; truth += test.truth[p]; hit += on[p] && test.truth[p] ? 1 : 0; }
        readout(host, `First <b>${count}</b> of ${ATOMS.length} atoms: <b>${percent(hit / truth)}</b> of the car patches of the test image marked, precision ${percent(all ? hit / all : 0)}`);
      }
      host.querySelector(".count").textContent = count + " of " + ATOMS.length;
      stage.dirty = true;
    }
    function pickAt(event) {
      const point = stage.point(event), r = stage.rects.atoms, side = r.w / TILE_COLS;
      const slot = inside(point, r) ? Math.floor((point[1] - r.y) / side) * TILE_COLS + Math.floor((point[0] - r.x) / side) : -1;
      const next = slot >= 0 && slot < ATOMS.length ? slot : -1;
      // A tap outside the atoms, or a mouse that moves off them, goes back to the head.
      if (next < 0 && event.type === "pointermove" && event.pointerType !== "mouse") return;
      if (next !== pick) { pick = next; show(); }
    }
    stage.canvas.addEventListener("pointermove", pickAt);
    stage.canvas.addEventListener("pointerdown", pickAt);
    stage.canvas.addEventListener("pointerleave", (event) => { if (pick >= 0 && event.pointerType === "mouse") { pick = -1; show(); } });
    slider.addEventListener("input", () => { count = Number(slider.value); pick = -1; show(); });
    stage.onFrame = () => { const a = lit.step(), b = tileLit.step(); return a || b; };
    show();
  }

  // ── Step 3: the co-occurrence graph in space, and what the head marks ──
  // Left: atoms as thumbnails in a ball that turns. The atoms from the exemplars sit in the core, the atoms that
  // the graph term adds lie around them. Right: a test image.
  function stepThree(host) {
    const GROUND = groundOf(host);
    const S = D.spread, A = D.acquire, KEPT = S.kept, COUNT = S.atoms.length, FLOW_GAP = 76;
    const CAMERA = 3.2, SPIN = 0.0022, TURN = 0.008, TAP_SLOP = 5, MAX_PITCH = 1.2;
    const test = { img: A.test.img, truth: A.test.truth, pixels: bits(A.test.pixels, A.pixel_grid * A.pixel_grid) };
    const pic = picture({ img: test.img, size: [1, 1] }, () => { stage.dirty = true; });
    // The sheets come as data URIs when the page has them: a canvas that holds an image file from disk gives WebGL no texture.
    const inline = window.CP.stepSheets || {};
    const sheets = [[A.sheet, "entry"], [S.sheet, "added"]].map(([sheet, name]) => ({ sheet, pic: picture({ img: inline[name] || sheet.img, size: [1, 1] }, () => { if (space) space.repaint(); stage.dirty = true; }) }));
    /** Draws the thumbnail of an atom into a square of the given side. */
    const paintTile = (ctx, slot, x, y, side) => {
      const added = slot >= KEPT, { sheet, pic: image } = sheets[added ? 1 : 0], i = added ? slot - KEPT : slot;
      if (image.image.complete && image.image.naturalWidth) {
        ctx.drawImage(image.image, (i % sheet.columns) * sheet.tile, Math.floor(i / sheet.columns) * sheet.tile, sheet.tile, sheet.tile, x, y, side, side);
      } else { ctx.fillStyle = IDLE; ctx.fillRect(x, y, side, side); }
    };
    // The graph is drawn by three.js on a canvas of its own, laid over its place in the figure. Without WebGL the
    // flat canvas draws it.
    const wrap = document.createElement("div");
    wrap.className = "stagewrap";
    host.querySelector("canvas").replaceWith(wrap);
    const flat = document.createElement("canvas"), deep = document.createElement("canvas");
    deep.className = "deep";
    deep.setAttribute("aria-hidden", "true");
    wrap.append(flat, deep);
    flat.setAttribute("aria-label", "Co-occurrence graph of the atoms of the car head, drawn in space, and the patches the head marks on a test image");
    const space = CP.graph3d ? CP.graph3d(deep, S.atoms.map((atom, slot) => ({
      position: S.position[slot], added: slot >= KEPT, unseen: !!S.unseen[slot], tile: (ctx, side) => paintTile(ctx, slot, 0, 0, side),
    })), S.links, { ground: GROUND, ink: INK, added: C.green, yellow: C.yellow }) : null;
    if (!space) deep.remove();
    const slider = host.querySelector('input[type="range"]');
    const lit = eased(PATCHES), glow = eased(COUNT), size = eased(COUNT);
    const linksOf = S.atoms.map(() => []);
    S.links.forEach(([i, j]) => { linksOf[i].push(j); linksOf[j].push(i); });
    const onPatch = Array.from({ length: PATCHES }, () => []);
    S.hits.forEach(([where], slot) => where.forEach((patch) => onPatch[patch].push(slot)));
    const tops = [S.before, S.after].map((weights) => Math.max(...weights.map(Math.abs)));
    let on = 1, pick = null;   // pick: { kind: "atom", slot } or { kind: "patch", patch }
    let yaw = 0.6, pitch = 0.28, drag = null, hover = false, drift = 0;
    let placed = [];           // per node: screen x, y, half side and depth, from the last frame

    const rates = (marks) => {
      let hit = 0, all = 0, truth = 0;
      for (let p = 0; p < PATCHES; p++) { all += marks[p]; truth += test.truth[p]; hit += marks[p] && test.truth[p] ? 1 : 0; }
      return `<b>${percent(hit / truth)}</b> of the car patches marked, precision ${percent(all ? hit / all : 0)}`;
    };
    const signed = (x) => (x < 0 ? "−" : "+") + Math.abs(x).toFixed(2);

    /** Screen place of every node: the ball is turned by yaw and pitch and seen from a camera on the z axis. */
    function place(r) {
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      const half = r.w / 2, reach = half * 0.8;
      return S.position.map(([x, y, z], slot) => {
        const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
        const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
        const scale = CAMERA / (CAMERA - z2);
        return { slot, x: r.x + half + x1 * reach * scale, y: r.y + r.h / 2 + y2 * reach * scale, depth: z2,
          half: r.w * 0.04 * scale * (0.5 + 0.5 * size.value[slot]) };
      });
    }

    const stage = makeStage(host,
      (width) => arrange(width, [["graph", 1.25, 1, 460], ["test", 1, 1]], FLOW_GAP),
      (ctx, r) => {
        label(ctx, `Co-occurrence graph, ${COUNT} atoms shown`, r.graph);
        label(ctx, "Test image", r.test);
        if (r.test.x > r.graph.x + r.graph.w) {
          const y = r.test.y + r.test.h / 2;
          drawArrow(ctx, [r.graph.x + r.graph.w + 8, y], [r.test.x - 8, y], "read");
        } else {
          const x = r.graph.x + r.graph.w / 2;
          drawArrow(ctx, [x, r.graph.y + r.graph.h + 8], [x, r.test.y - LABEL_H - 6], "read");
        }
        const focus = pick && pick.kind === "atom" ? pick.slot : -1;
        if (space) {
          Object.assign(deep.style, { left: r.graph.x + "px", top: r.graph.y + "px", width: r.graph.w + "px", height: r.graph.h + "px" });
          space.resize(Math.round(r.graph.w), Math.round(r.graph.h));
          placed = space.render({ yaw, pitch, glow: glow.value, size: size.value, focus, calm })
            .map((node) => Object.assign(node, { x: node.x + r.graph.x, y: node.y + r.graph.y }));
        } else drawFlat(ctx, r, focus);
        drawImage(ctx, pic, r.test);
        for (let p = 0; p < PATCHES; p++) {
          const v = lit.value[p];
          if (v < 0.02) continue;
          const [x, y, w, h] = patchRect(p, r.test);
          // Green: a patch that only the head with the graph term marks.
          const gained = on && !pick && S.marks[1][p] && !S.marks[0][p];
          ctx.fillStyle = rgba(gained ? C.green : C.blue, v); ctx.fillRect(x, y, w, h);
        }
        drawMask(ctx, test.pixels, A.pixel_grid, r.test);
        if (pick && pick.kind === "patch") drawPick(ctx, pick.patch, r.test);
      });

    /** The graph on the flat canvas, for a browser without WebGL. */
    function drawFlat(ctx, r, focus) {
        // Without the wire frame of the scene, a flat disc stands for the ball.
        ctx.fillStyle = rgba(C.ink, 0.035); ctx.strokeStyle = rgba(C.ink, 0.12); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(r.graph.x + r.graph.w / 2, r.graph.y + r.graph.h / 2, r.graph.w / 2 - 1, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        placed = place(r.graph);
        ctx.lineWidth = 1;
        for (const strong of [false, true]) {
          ctx.strokeStyle = strong ? rgba(C.ink, 0.75) : rgba(C.ink, 0.16);
          ctx.lineWidth = strong ? 1.5 : 1;
          ctx.beginPath();
          for (const [i, j] of S.links) {
            const mine = i === focus || j === focus;
            if (mine !== strong) continue;
            if (!strong && Math.min(glow.value[i], glow.value[j]) < 0.5) continue;   // a link shows when both atoms have weight
            ctx.moveTo(placed[i].x, placed[i].y); ctx.lineTo(placed[j].x, placed[j].y);
          }
          ctx.stroke();
        }
        placed.slice().sort((a, b) => a.depth - b.depth).forEach((node) => {
          const slot = node.slot, added = slot >= KEPT;
          const x = node.x - node.half, y = node.y - node.half, side = node.half * 2;
          ctx.globalAlpha = 0.18 + 0.82 * glow.value[slot];
          paintTile(ctx, slot, x, y, side);
          // The frame tells where the atom comes from: dark for the exemplars, green for the graph term.
          ctx.strokeStyle = slot === focus ? C.yellow : added ? C.green : INK;
          ctx.lineWidth = slot === focus ? 3 : 1.5;
          ctx.strokeRect(x, y, side, side);
          if (S.unseen[slot]) {   // an atom that is inactive on every exemplar
            ctx.fillStyle = INK; ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5;
            ctx.beginPath(); ctx.arc(x + side, y, 4, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
          }
          ctx.globalAlpha = 1;
        });
    }

    function show() {
      const weights = on ? S.after : S.before;
      const inHead = (slot) => (weights[slot] !== 0 ? 1 : 0);
      // Square-root scale: a few atoms carry most of the weight, and the small ones should stay visible.
      S.atoms.forEach((atom, slot) => { size.target[slot] = Math.sqrt(Math.abs(weights[slot]) / tops[on]); });
      if (pick && pick.kind === "atom") {
        const slot = pick.slot, [where] = S.hits[slot];
        for (let p = 0; p < PATCHES; p++) lit.target[p] = 0;
        where.forEach((patch) => { lit.target[patch] = 0.7; });
        S.atoms.forEach((atom, i) => { glow.target[i] = i === slot || linksOf[slot].includes(i) ? 1 : 0.12; });
        const unseen = S.unseen[slot] ? `, inactive on all ${S.exemplars_total} exemplars` : "";
        readout(host, `Atom <b>#${S.atoms[slot]}</b>${unseen}: weight ${S.before[slot].toFixed(1)} without the graph term, <b>${S.after[slot].toFixed(1)}</b> with it. <b>${S.linked[slot]}</b> of its ${S.neighbours[slot]} graph neighbours carry weight`);
      } else if (pick) {
        const p = pick.patch;
        for (let q = 0; q < PATCHES; q++) lit.target[q] = 0;
        S.atoms.forEach((atom, i) => { glow.target[i] = onPatch[p].includes(i) ? 1 : 0.12; });
        const before = S.plain_score[p] + S.bias[0], after = S.parts[0][p] + S.parts[1][p] + S.bias[1];
        readout(host, `Score of this patch without the graph term: <b>${signed(before)}</b>. With it: <b>${signed(after)}</b> (atoms from the exemplars ${signed(S.parts[0][p])}, added atoms ${signed(S.parts[1][p])}, bias ${signed(S.bias[1])}). A patch is marked from 0`);
      } else {
        for (let p = 0; p < PATCHES; p++) lit.target[p] = on ? (S.marks[1][p] ? (S.marks[0][p] ? 0.55 : 0.75) : 0) : (S.marks[0][p] ? 0.55 : 0);
        S.atoms.forEach((atom, slot) => { glow.target[slot] = inHead(slot); });
        readout(host, on
          ? `Graph term on: <b>${number(S.head_atoms[1])}</b> atoms, ${S.unseen_total} of them inactive on every exemplar. ${rates(S.marks[1])}`
          : `Graph term off: <b>${S.head_atoms[0]}</b> atoms. ${rates(S.marks[0])}`);
      }
      host.querySelector(".rho").textContent = on ? `ρ = ${S.rho} (chosen on validation)` : "off";
      stage.dirty = true;
    }
    /** The node or patch under a point; the node nearest to the viewer wins. */
    function under(point) {
      const r = stage.rects;
      if (inside(point, r.test)) return { kind: "patch", patch: patchAt(point, r.test) };
      let best = null;
      for (const node of placed) {
        const reach = Math.max(node.half, 9);
        if (Math.abs(point[0] - node.x) > reach || Math.abs(point[1] - node.y) > reach) continue;
        if (!best || node.depth > best.depth) best = node;
      }
      return best ? { kind: "atom", slot: best.slot } : null;
    }
    const same = (a, b) => (!a && !b) || (a && b && a.kind === b.kind && a.slot === b.slot && a.patch === b.patch);
    const choose = (next) => { if (!same(next, pick)) { pick = next; show(); } };

    wrap.style.touchAction = "pan-y";   // a sideways drag turns the ball, a vertical one scrolls the page
    wrap.addEventListener("pointerdown", (event) => {
      const point = stage.point(event);
      if (inside(point, stage.rects.graph)) {
        drag = { from: point, last: point, moved: false, id: event.pointerId };
        wrap.setPointerCapture(event.pointerId);
      } else choose(under(point));
    });
    wrap.addEventListener("pointermove", (event) => {
      const point = stage.point(event);
      hover = event.pointerType === "mouse";
      if (drag) {
        if (!drag.moved && Math.hypot(point[0] - drag.from[0], point[1] - drag.from[1]) > TAP_SLOP) drag.moved = true;
        if (drag.moved) {
          drift = (point[0] - drag.last[0]) * TURN;
          yaw += drift;
          pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, pitch + (point[1] - drag.last[1]) * TURN));
          wrap.style.cursor = "grabbing";
          stage.dirty = true;
        }
        drag.last = point;
        return;
      }
      if (event.pointerType !== "mouse") return;
      wrap.style.cursor = inside(point, stage.rects.graph) ? "grab" : "default";
      choose(under(point));
    });
    const release = (event) => {
      if (!drag) return;
      const tapped = !drag.moved;
      drag = null;
      wrap.style.cursor = "grab";
      if (tapped) choose(under(stage.point(event)));   // a tap picks the atom under it, or clears the pick
    };
    wrap.addEventListener("pointerup", release);
    wrap.addEventListener("pointercancel", () => { drag = null; });
    wrap.addEventListener("pointerleave", (event) => { hover = false; if (pick && event.pointerType === "mouse" && !drag) { pick = null; show(); } });
    slider.addEventListener("input", () => { on = Number(slider.value); pick = null; show(); });
    slider.value = on;
    stage.onFrame = () => {
      const a = lit.step(), b = glow.step(), c = size.step();
      // The ball turns slowly on its own while nothing is held, picked or pointed at.
      const turning = !calm && !drag && !pick && !hover;
      if (turning) yaw += SPIN;
      // After a drag the ball keeps some of its speed.
      const coasting = !drag && Math.abs(drift) > 0.0005;
      if (coasting) { yaw += drift; drift *= 0.93; }
      return a || b || c || turning || coasting || (space ? space.moving : false);
    };
    show();
  }

  const BUILD = { "1": stepOne, "2": stepTwo, "3": stepThree };
  stages.forEach((host) => BUILD[host.dataset.stage](host));
})();
