/* The co-occurrence graph of step 3, drawn in space with three.js: one square thumbnail per atom, one line per link.
   Depth is shown two ways. Fog: a node fades to the colour of the panel as it moves to the back.
   Depth of field: a node away from the focal plane is drawn blurred, from the smaller levels of its texture.
   The module only draws. The caller owns the turn of the ball, the pick and the state of every node. */
(function () {
  "use strict";
  const CP = (window.CP = window.CP || {});
  const THREE = window.THREE;

  const FOV = 34, CAMERA_Z = 3.5, BALL = 1.12;      // the ball of radius 1 fills the view with a small margin
  const NODE = 0.16;                                // side of a node of full weight, in ball radii
  const SMALL = 0.6;                                // a node of no weight keeps this share of the side
  const TILE = 64;                                  // side of a node texture; a power of two, so it has every level
  const BLUR_PER_UNIT = 1.9, BLUR_MAX = 3.2;        // texture levels of blur per unit of distance from the focal plane
  const FOG_NEAR = 0.35, FOG_FAR = -1.1, FOG_MAX = 0.82;
  const FRAME = 0.07, FRAME_FOCUS = 0.12;
  const RING_STEPS = 72, RING_MARGIN = 1.05;        // a ring is a polygon; it lies a little outside the nodes it holds
  const RING_FOG = 0.72;                            // the least fog of a ring, so the wire frame stays behind the graph           // width of the frame of a node, as a share of its side

  const VERTEX = `
    varying vec2 vUv;
    void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
  const FRAGMENT = `
    uniform sampler2D map;
    uniform vec3 frame, ground;
    uniform float blur, fog, opacity, edge, unseen;
    varying vec2 vUv;
    void main() {
      vec3 colour = texture2D(map, vUv, blur).rgb;
      vec2 side = min(vUv, 1.0 - vUv);
      float rim = 1.0 - smoothstep(edge, edge + 0.02 + 0.03 * blur, min(side.x, side.y));
      colour = mix(colour, frame, rim);
      // The mark of an atom that no exemplar shows: a dark dot in the top right corner.
      float mark = unseen * (1.0 - smoothstep(0.13, 0.16, distance(vUv, vec2(0.8, 0.8))));
      colour = mix(colour, vec3(0.11), mark);
      colour = mix(colour, vec3(1.0), unseen * (smoothstep(0.16, 0.18, distance(vUv, vec2(0.8, 0.8))) - smoothstep(0.2, 0.22, distance(vUv, vec2(0.8, 0.8)))));
      gl_FragColor = vec4(mix(colour, ground, fog), opacity);
    }`;

  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

  /** Builds the scene on a canvas. `nodes` is a list of { position: [x, y, z], added, unseen, tile: (ctx, side) => void }. */
  CP.graph3d = function (canvas, nodes, links, colours) {
    if (!THREE) return null;
    let renderer;
    try { renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true }); } catch (error) { return null; }
    // Colours go to the screen as they are written: the textures and the page share one colour space.
    THREE.ColorManagement.enabled = false;
    renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    renderer.setClearColor(0x000000, 0);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 20);
    camera.position.set(0, 0, CAMERA_Z);
    const ground = rgb(colours.ground), ink = rgb(colours.ink), added = rgb(colours.added), yellow = rgb(colours.yellow);

    const plane = new THREE.PlaneGeometry(1, 1);
    const meshes = nodes.map((node) => {
      const tile = document.createElement("canvas");
      tile.width = tile.height = TILE;
      const texture = new THREE.CanvasTexture(tile);
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      texture.generateMipmaps = true;
      const paint = () => { node.tile(tile.getContext("2d"), TILE); texture.needsUpdate = true; };
      paint();
      const material = new THREE.ShaderMaterial({
        vertexShader: VERTEX, fragmentShader: FRAGMENT, transparent: true, depthWrite: false,
        uniforms: {
          map: { value: texture }, frame: { value: new THREE.Vector3(...(node.added ? added : ink)) },
          ground: { value: new THREE.Vector3(...ground) }, blur: { value: 0 }, fog: { value: 0 },
          opacity: { value: 1 }, edge: { value: FRAME }, unseen: { value: node.unseen ? 1 : 0 },
        },
      });
      const mesh = new THREE.Mesh(plane, material);
      mesh.userData.paint = paint;
      scene.add(mesh);
      return mesh;
    });

    const lineMaterial = (opacity) => new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity, depthWrite: false });
    const faint = new THREE.LineSegments(new THREE.BufferGeometry(), lineMaterial(0.3));
    const strong = new THREE.LineSegments(new THREE.BufferGeometry(), lineMaterial(1));
    for (const lines of [faint, strong]) {
      lines.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(links.length * 6), 3));
      lines.geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(links.length * 6), 3));
      lines.renderOrder = -1;
      lines.frustumCulled = false;
      scene.add(lines);
    }

    // The wire frame: three great circles of the ball, and three of the core that holds the atoms from the exemplars.
    const reachOf = (list) => Math.max(...list.map((node) => Math.hypot(...node.position)));
    const radii = [reachOf(nodes) * RING_MARGIN, reachOf(nodes.filter((node) => !node.added)) * RING_MARGIN];
    const ringPoints = [];
    for (const radius of radii) {
      for (let axis = 0; axis < 3; axis++) {
        for (let step = 0; step < RING_STEPS; step++) {
          for (const at of [step, step + 1]) {
            const angle = (at / RING_STEPS) * 2 * Math.PI, a = radius * Math.cos(angle), b = radius * Math.sin(angle);
            ringPoints.push(axis === 0 ? [0, a, b] : axis === 1 ? [a, 0, b] : [a, b, 0]);
          }
        }
      }
    }
    // The outline of each ball as the viewer sees it. It does not turn.
    const turning = ringPoints.length;
    for (const radius of radii) {
      for (let step = 0; step < RING_STEPS; step++) {
        for (const at of [step, step + 1]) {
          const angle = (at / RING_STEPS) * 2 * Math.PI;
          ringPoints.push([radius * Math.cos(angle), radius * Math.sin(angle), 0]);
        }
      }
    }
    const rings = new THREE.LineSegments(new THREE.BufferGeometry(), lineMaterial(0.55));
    rings.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(ringPoints.length * 3), 3));
    rings.geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(ringPoints.length * 3), 3));
    rings.renderOrder = -2;
    rings.frustumCulled = false;
    scene.add(rings);

    let width = 0, height = 0, focal = FOG_NEAR;
    const turned = nodes.map(() => [0, 0, 0]);
    const corner = new THREE.Vector3();
    const fogAt = (z) => FOG_MAX * Math.min(1, Math.max(0, (FOG_NEAR - z) / (FOG_NEAR - FOG_FAR)));

    return {
      moving: false,   // the focal plane is still on its way: the caller keeps drawing frames
      /** A thumbnail sheet has loaded: paint the node textures again. */
      repaint() { meshes.forEach((mesh) => mesh.userData.paint()); },
      resize(w, h) {
        if (w === width && h === height) return;
        width = w; height = h;
        renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
        renderer.setSize(w, h, false);
        camera.aspect = w / h;
        // The whole ball stays in view on a canvas of any shape.
        const fit = Math.atan(BALL / Math.sqrt(CAMERA_Z * CAMERA_Z - BALL * BALL)) * 2;
        camera.fov = (Math.max(fit, 2 * Math.atan(Math.tan(fit / 2) / Math.min(1, camera.aspect))) * 180) / Math.PI;
        camera.updateProjectionMatrix();
      },
      /** Draws one frame. `state` gives yaw and pitch, per node `glow` (0..1) and `size` (0..1), the picked node `focus`
          (or -1) and `calm` (no easing). Returns the place of every node on the canvas: { slot, x, y, half, depth }. */
      render(state) {
        const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw), cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
        const turn = ([x, y, z]) => {
          const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
          return [x1, -(y * cp - z1 * sp), y * sp + z1 * cp];   // the page has y down, the scene has y up
        };
        nodes.forEach((node, slot) => { turned[slot] = turn(node.position); });
        const ringAt = rings.geometry.attributes.position.array, ringColour = rings.geometry.attributes.color.array;
        ringPoints.forEach((point, i) => {
          const at = i < turning ? turn(point) : point, fog = i < turning ? Math.max(RING_FOG, fogAt(at[2]) + 0.12) : RING_FOG - 0.12;
          ringAt.set(at, i * 3);
          ringColour.set(ink.map((c, k) => c + (ground[k] - c) * Math.min(1, fog)), i * 3);
        });
        rings.geometry.attributes.position.needsUpdate = true;
        rings.geometry.attributes.color.needsUpdate = true;
        // The focal plane rests on the front of the ball and moves to a picked node.
        const aim = state.focus >= 0 ? turned[state.focus][2] : FOG_NEAR + 0.3;
        focal += (aim - focal) * (state.calm ? 1 : 0.12);
        this.moving = Math.abs(aim - focal) > 0.004;
        const placed = meshes.map((mesh, slot) => {
          const [x, y, z] = turned[slot], glow = state.glow[slot], focus = slot === state.focus;
          const side = NODE * (SMALL + (1 - SMALL) * state.size[slot]) * (focus ? 1.25 : 1);
          mesh.position.set(x, y, z);
          mesh.scale.set(side, side, 1);
          mesh.renderOrder = focus ? 2 : 0;
          const u = mesh.material.uniforms;
          // With a pick, the picked node and its neighbours are sharp at any depth and the rest is out of focus.
          const away = state.focus >= 0 ? (glow > 0.5 ? 0 : 2.4) : Math.abs(z - focal) * BLUR_PER_UNIT;
          u.blur.value = focus ? 0 : Math.min(BLUR_MAX, away + (1 - glow) * 1.2);
          u.fog.value = focus || (state.focus >= 0 && glow > 0.5) ? 0 : fogAt(z);
          u.opacity.value = 0.14 + 0.86 * glow;
          u.edge.value = focus ? FRAME_FOCUS : FRAME;
          u.frame.value.set(...(focus ? yellow : nodes[slot].added ? added : ink));
          corner.set(x, y, z).project(camera);
          const px = (corner.x * 0.5 + 0.5) * width, py = (-corner.y * 0.5 + 0.5) * height;
          corner.set(x + side / 2, y, z).project(camera);
          return { slot, x: px, y: py, half: (corner.x * 0.5 + 0.5) * width - px, depth: z };
        });
        for (const lines of [faint, strong]) {
          const position = lines.geometry.attributes.position.array, colour = lines.geometry.attributes.color.array;
          let count = 0;
          for (const [i, j] of links) {
            const mine = i === state.focus || j === state.focus;
            if (mine !== (lines === strong)) continue;
            const shown = Math.min(state.glow[i], state.glow[j]);
            if (!mine && shown < 0.5) continue;   // a link shows when both of its atoms have weight
            for (const slot of [i, j]) {
              const [x, y, z] = turned[slot], fog = mine ? 0 : Math.max(fogAt(z), 0.55);
              position.set([x, y, z], count * 3);
              colour.set(ink.map((c, k) => c + (ground[k] - c) * fog), count * 3);
              count++;
            }
          }
          lines.geometry.setDrawRange(0, count);
          lines.geometry.attributes.position.needsUpdate = true;
          lines.geometry.attributes.color.needsUpdate = true;
        }
        renderer.render(scene, camera);
        return placed;
      },
    };
  };
})();
