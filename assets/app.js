// Hyperlyve static explorer. Scenes (enumeration + per-cell verification)
// are precomputed by tools/build_data.py; this file only draws them and
// integrates trajectories (assets/model.js).
import { integrate, makeDynamics, makeV } from "./model.js";

const $ = (id) => document.getElementById(id);
const SUBDIV = 8; // sub-triangles per edge when shading the nonlinear V̇

const S = {
  manifest: null,
  cache: new Map(),
  system: "akp",
  vkind: "valid",
  view: "lyap",
  layers: 2,
  flat: false,
  scene: null,
  sceneId: null,
  trajectories: [],
  camera: null,
  cameraKey: null,
  anim: null,
};

const V_ORDER = ["quad", "badquad", "cegis", "valid"];
const CEX_KIND = {
  decrease: { label: "dV/dt ≥ 0 (decrease fails)", symbol: "diamond" },
  positive: { label: "V ≤ 0 (positivity fails)", symbol: "square" },
  decrease_unverified: { label: "unverified (budget exhausted)", symbol: "circle-open" },
  origin: { label: "V(0) ≠ 0", symbol: "cross" },
};

/* ── Theme tokens ─────────────────────────────────────────────────────── */

const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");
function tok() {
  const dark = darkQuery.matches;
  const css = getComputedStyle(document.documentElement);
  const v = (n) => css.getPropertyValue(n).trim();
  return {
    dark,
    bg: v("--bg"),
    ink: v("--ink"),
    ink2: v("--ink2"),
    muted: v("--muted"),
    hair: v("--hair"),
    line: dark ? "#0b0b0b" : "#111111",
    box: dark ? "#6f6e68" : "#9a9890",
    zero: dark ? "rgba(200,200,190,0.28)" : "rgba(90,90,85,0.22)",
    zeroLine: dark ? "#e8e6dc" : "#2b2b28",
    traj: dark ? "#3fd13f" : "#008300",
    // Diverging blue↔red, neutral midpoint exactly at V̇ = 0.
    diverging: [
      [0.0, "#0d366b"],
      [0.25, "#2a78d6"],
      [0.42, "#9ec5f4"],
      [0.5, dark ? "#4a4a46" : "#f0efec"],
      [0.58, "#f3b0aa"],
      [0.75, "#e34948"],
      [1.0, "#8f1f1e"],
    ],
    cex: {
      decrease: "#ffd21f",
      positive: "#b04ee8",
      decrease_unverified: "#f08a24",
      origin: "#ff3d9a",
    },
    // Enumeration: soft region hues (no navy/orange: those are the lines).
    regions: ["#7cc6b8", "#b6a3e6", "#f2c86b", "#8fbf6a", "#f19bb5", "#86b8ec", "#d6b48e", "#c7d36a"],
    layerLine: ["#13315c", "#e8590c", "#7a1fa2"],
  };
}

/* ── Data ─────────────────────────────────────────────────────────────── */

async function getJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

function sceneId(system, vkind) {
  const id = `${system}__${vkind}`;
  return S.manifest.aliases[id] || id;
}

async function loadScene(id) {
  if (!S.cache.has(id)) S.cache.set(id, getJSON(`data/${id}.json`));
  return S.cache.get(id);
}

function vkindsFor(system) {
  const out = V_ORDER.slice();
  if (S.manifest.scenes[`${system}__nnvalid`]) out.push("nnvalid");
  return out;
}

/* ── Controls ─────────────────────────────────────────────────────────── */

function verdictClass(v) {
  return v === "VERIFIED" ? "ok" : v === "INVALID" ? "bad" : "unv";
}

function setSeg(el, value) {
  for (const b of el.querySelectorAll("button"))
    b.setAttribute("aria-checked", String(b.dataset.v === String(value)));
}

function buildControls() {
  const sysSeg = $("sys-seg");
  sysSeg.innerHTML = "";
  sysSeg.classList.add("seg-wrap");
  for (const [id, sys] of Object.entries(S.manifest.systems)) {
    const b = document.createElement("button");
    b.dataset.v = id;
    b.setAttribute("role", "radio");
    b.textContent = sys.label;
    b.onclick = () => { S.system = id; if (!vkindsFor(id).includes(S.vkind)) S.vkind = "valid"; update(); };
    sysSeg.appendChild(b);
  }
  for (const b of $("view-seg").querySelectorAll("button"))
    b.onclick = () => { S.view = b.dataset.v; update(); };
  $("opt-cex").onchange = render;
  $("opt-zero").onchange = render;
  $("opt-flat").onchange = () => { S.flat = $("opt-flat").checked; S.camera = null; updateHint(); render(); };
  $("opt-traj").onchange = () => { updateHint(); };
  $("clear-traj").onclick = () => { S.trajectories = []; render(); };
}

function buildVSeg() {
  const seg = $("v-seg");
  seg.innerHTML = "";
  for (const vk of vkindsFor(S.system)) {
    const id = sceneId(S.system, vk);
    const meta = S.manifest.scenes[id];
    const b = document.createElement("button");
    b.dataset.v = vk;
    b.setAttribute("role", "radio");
    const dot = document.createElement("span");
    dot.className = `dot ${verdictClass(meta.verdict)}`;
    dot.title = meta.verdict;
    const label = document.createElement("span");
    label.textContent = S.manifest.vkinds[vk];
    b.append(dot, label);
    b.onclick = () => { S.vkind = vk; update(); };
    seg.appendChild(b);
  }
  setSeg(seg, S.vkind);
}

function buildLayerSeg(scene) {
  const seg = $("layer-seg");
  seg.innerHTML = "";
  const L = scene.neurons.length;
  if (S.layers > L) S.layers = L;
  for (let l = 1; l <= L; l++) {
    const b = document.createElement("button");
    b.dataset.v = l;
    b.setAttribute("role", "radio");
    b.textContent = l === 1 ? "Layer 1" : `Layers 1–${l}`;
    b.onclick = () => { S.layers = l; setSeg(seg, l); render(); };
    seg.appendChild(b);
  }
  seg.hidden = L < 2;
  setSeg(seg, S.layers);
}

function updateHint() {
  const armed = S.view === "lyap" && $("opt-traj").checked;
  const h = $("hint");
  h.classList.toggle("armed", armed);
  h.textContent = armed
    ? "Tap the surface to start a trajectory · drag to rotate"
    : S.view === "enum" && S.flat ? "Drag to pan · pinch to zoom" : "Drag to rotate · pinch to zoom";
}

function fmt(x, d = 3) {
  if (x === 0) return "0";
  const a = Math.abs(x);
  if (a >= 1e4 || a < 1e-3) return x.toExponential(d - 1).replace("e+", "e");
  return Number(x.toPrecision(d)).toString();
}

function markerSVG(type, t) {
  const c = t.cex[type];
  const shapes = {
    decrease: `<path d="M7 1 L13 7 L7 13 L1 7 Z" fill="${c}" stroke="#111" stroke-width="1.2"/>`,
    positive: `<rect x="2" y="2" width="10" height="10" fill="${c}" stroke="#111" stroke-width="1.2"/>`,
    decrease_unverified: `<circle cx="7" cy="7" r="5" fill="none" stroke="${c}" stroke-width="2.4"/>`,
    origin: `<path d="M7 1 V13 M1 7 H13" stroke="${c}" stroke-width="3"/>`,
  };
  return `<svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">${shapes[type] || ""}</svg>`;
}

function renderInfo(scene) {
  const t = tok();
  const sys = S.manifest.systems[S.system];
  $("sys-eq").textContent = sys.equation;
  const v = $("verdict");
  v.className = `verdict ${verdictClass(scene.verdict)}`;
  v.textContent = { VERIFIED: "✓ VERIFIED", INVALID: "✗ INVALID", UNVERIFIED: "? UNVERIFIED", ERROR: "! ERROR" }[scene.verdict] || scene.verdict;

  const arch = ["2", ...scene.neurons, "1"].join(" → ");
  const regions = scene.layer_cells.map((n, i) => `${n}`).join(" → ");
  const rows = [
    ["Network", `${arch} ReLU`],
    [scene.neurons.length > 1 ? "Regions by layer" : "Regions", regions],
    ["Enumerate + verify", `${fmt(scene.t_enum, 2)} s + ${fmt(scene.t_verify, 2)} s`],
    ["Hole (no dV/dt check)", `|xᵢ| ≤ ${scene.hole < 1e-3 ? scene.hole.toExponential(0) : scene.hole}`],
  ];
  $("stats").innerHTML = rows.map(([k, val]) => `<dt>${k}</dt><dd>${val}</dd>`).join("");

  const types = Object.entries(scene.cex_types);
  $("cex-list").innerHTML = types.length
    ? types.map(([k, n]) =>
        `<li>${markerSVG(k, t)}<span><b>${n}</b> × ${(CEX_KIND[k] || { label: k }).label}</span></li>`).join("")
    : `<li>No counterexamples: every region passes.</li>`;

  let note = scene.note;
  if (S.manifest.aliases[`${S.system}__${S.vkind}`])
    note = "For the cubic system the CPA quadratic already verifies, so it is the valid certificate. " + note;
  $("sys-about").textContent = sys.about;
  $("note").textContent = note;
}

/* ── Geometry → traces ────────────────────────────────────────────────── */

function zStats(scene) {
  let lo = 0, hi = -Infinity;
  for (const c of scene.cells) for (const z of c.v) { lo = Math.min(lo, z); hi = Math.max(hi, z); }
  const span = hi - lo || 1;
  return { lo, hi, span, eps: span * 0.006 };
}

function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const i = (sorted.length - 1) * q, lo = Math.floor(i);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (i - lo);
}

/** Lyapunov view surface: each cell fan-triangulated and subdivided so the
 *  (nonlinear) V̇ = ∇V·f(x) is sampled densely; V is exact (affine per cell). */
function lieMesh(scene, f, t) {
  const x = [], y = [], z = [], raw = [], I = [], J = [], K = [];
  const N = SUBDIV;
  for (const cell of scene.cells) {
    const [gx, gy] = cell.grad;
    const P = cell.verts, Vv = cell.v;
    for (let k = 1; k < P.length - 1; k++) {
      const A = [P[0][0], P[0][1], Vv[0]], B = [P[k][0], P[k][1], Vv[k]], C = [P[k + 1][0], P[k + 1][1], Vv[k + 1]];
      const base = x.length;
      const idx = (i, j) => base + (i * (2 * N + 3 - i)) / 2 + j; // row i has N+1-i points
      for (let i = 0; i <= N; i++) {
        for (let j = 0; j <= N - i; j++) {
          const a = i / N, b = j / N;
          const px = A[0] + (B[0] - A[0]) * a + (C[0] - A[0]) * b;
          const py = A[1] + (B[1] - A[1]) * a + (C[1] - A[1]) * b;
          const pz = A[2] + (B[2] - A[2]) * a + (C[2] - A[2]) * b;
          const fp = f([px, py]);
          x.push(px); y.push(py); z.push(pz);
          raw.push(gx * fp[0] + gy * fp[1]);
        }
      }
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N - i; j++) {
          I.push(idx(i, j)); J.push(idx(i + 1, j)); K.push(idx(i, j + 1));
          if (i + j < N - 1) { I.push(idx(i + 1, j)); J.push(idx(i + 1, j + 1)); K.push(idx(i, j + 1)); }
        }
      }
    }
  }
  // Signed square-root scale so small positive V̇ (the violations) still reads red.
  const m = Math.max(quantile(raw.map(Math.abs).sort((a, b) => a - b), 0.98), 1e-12);
  const s = raw.map((l) => Math.sign(l) * Math.min(1, Math.sqrt(Math.abs(l) / m)));
  const ticks = [-1, -0.5, 0, 0.5, 1];
  return {
    type: "mesh3d", x, y, z, i: I, j: J, k: K,
    intensity: s, cmin: -1, cmax: 1,
    colorscale: t.diverging,
    customdata: raw,
    hovertemplate: "V = %{z:.4g}<br>dV/dt = %{customdata:.4g}<extra></extra>",
    flatshading: false,
    lighting: { ambient: 0.85, diffuse: 0.3, specular: 0.02, roughness: 1, fresnel: 0 },
    colorbar: {
      title: { text: "dV/dt = ∇V·f", side: "right", font: { size: 12, color: t.ink2 } },
      tickvals: ticks,
      ticktext: ticks.map((v) => fmt(Math.sign(v) * v * v * m, 2)),
      thickness: 12, len: 0.5, x: 1.0, outlinewidth: 0,
      tickfont: { size: 11, color: t.muted },
    },
    name: "V(x)", showlegend: false,
  };
}

function mixHex(a, b, w) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [A, B] = [p(a), p(b)];
  return "#" + A.map((c, i) => Math.round(c + (B[i] - c) * w).toString(16).padStart(2, "0")).join("");
}

function enumMesh(scene, t, flat) {
  const x = [], y = [], z = [], I = [], J = [], K = [], fc = [], text = [];
  const L = scene.neurons.length;
  const deep = S.layers >= 2 && L >= 2;
  const shades = [0.0, 0.42, -0.22, 0.24, 0.6, -0.1];
  for (const cell of scene.cells) {
    const hue = t.regions[cell.col[0] % t.regions.length];
    let color = mixHex(hue, t.dark ? "#1a1a19" : "#ffffff", t.dark ? 0.25 : 0.2);
    if (deep) {
      const sh = shades[cell.col[1] % shades.length];
      color = sh >= 0 ? mixHex(color, t.dark ? "#1a1a19" : "#ffffff", sh) : mixHex(color, "#000000", -sh);
    }
    const base = x.length;
    cell.verts.forEach((p, k) => {
      x.push(p[0]); y.push(p[1]); z.push(flat ? 0 : cell.v[k]);
      text.push(`layer-1 region ${cell.ids[0] + 1}` + (L > 1 ? `<br>layer-2 region ${cell.ids[1] + 1}` : ""));
    });
    for (let k = 1; k < cell.verts.length - 1; k++) {
      I.push(base); J.push(base + k); K.push(base + k + 1); fc.push(color);
    }
  }
  return {
    type: "mesh3d", x, y, z, i: I, j: J, k: K, facecolor: fc, text,
    hovertemplate: "%{text}<extra></extra>",
    flatshading: true,
    lighting: { ambient: 0.9, diffuse: 0.25, specular: 0, roughness: 1, fresnel: 0 },
    name: "regions", showlegend: false,
  };
}

function edgeTrace(edges, color, width, zOf, name, showlegend = false) {
  const x = [], y = [], z = [];
  for (const e of edges) {
    x.push(e.a[0], e.b[0], null);
    y.push(e.a[1], e.b[1], null);
    z.push(zOf(e.va), zOf(e.vb), null);
  }
  return {
    type: "scatter3d", mode: "lines", x, y, z,
    line: { color, width }, hoverinfo: "skip", name, showlegend,
  };
}

function zeroPlane(scene, t) {
  const [[xl, xh], [yl, yh]] = scene.domain;
  return {
    type: "mesh3d",
    x: [xl, xh, xh, xl], y: [yl, yl, yh, yh], z: [0, 0, 0, 0],
    i: [0, 0], j: [1, 2], k: [2, 3],
    color: t.zero, opacity: t.dark ? 0.35 : 0.28,
    hoverinfo: "skip", name: "V = 0", showlegend: false,
    lighting: { ambient: 1, diffuse: 0, specular: 0 },
  };
}

/** {V = 0} crosses each cell in one straight segment (V is affine there). */
function zeroLevel(scene, t, eps) {
  const x = [], y = [], z = [];
  const tol = 1e-12;
  for (const c of scene.cells) {
    const n = c.verts.length, pts = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n, vi = c.v[i], vj = c.v[j];
      if ((vi < -tol && vj > tol) || (vi > tol && vj < -tol)) {
        const s = vi / (vi - vj);
        pts.push([c.verts[i][0] + s * (c.verts[j][0] - c.verts[i][0]), c.verts[i][1] + s * (c.verts[j][1] - c.verts[i][1])]);
      }
    }
    if (pts.length === 2) { x.push(pts[0][0], pts[1][0], null); y.push(pts[0][1], pts[1][1], null); z.push(eps, eps, null); }
  }
  return {
    type: "scatter3d", mode: "lines", x, y, z,
    line: { color: t.zeroLine, width: 5, dash: "dash" },
    name: "V = 0 level set", showlegend: x.length > 0, hoverinfo: "skip",
  };
}

function cexTraces(scene, t, eps) {
  const groups = {};
  for (const c of scene.cex) (groups[c.type] ||= []).push(c);
  return Object.entries(groups).map(([type, list]) => {
    const kind = CEX_KIND[type] || { label: type, symbol: "circle" };
    const open = kind.symbol.endsWith("-open") || kind.symbol === "cross";
    return {
      type: "scatter3d", mode: "markers",
      x: list.map((c) => c.point[0]), y: list.map((c) => c.point[1]), z: list.map((c) => c.v + 3 * eps),
      marker: {
        symbol: kind.symbol, size: 7, color: t.cex[type] || "#ff00ff",
        line: open ? undefined : { color: "#111", width: 1.5 },
      },
      text: list.map((c) => `${kind.label}<br>x = (${fmt(c.point[0])}, ${fmt(c.point[1])})<br>value = ${fmt(c.value)}`),
      hovertemplate: "%{text}<extra></extra>",
      name: `${kind.label} (${list.length})`,
    };
  });
}

/* ── Trajectories ─────────────────────────────────────────────────────── */

function addTrajectory(x0) {
  const scene = S.scene;
  const f = makeDynamics(scene.system, S.manifest.systems[scene.system]);
  const V = makeV(scene.net);
  const { pts, ts, status } = integrate(f, x0, scene.domain);
  const stride = Math.max(1, Math.ceil(pts.length / 700));
  const keep = pts.filter((_, i) => i % stride === 0 || i === pts.length - 1);
  const kt = ts.filter((_, i) => i % stride === 0 || i === pts.length - 1);
  S.trajectories.push({ pts: keep, ts: kt, v: keep.map(V), status });
  if (S.trajectories.length > 8) S.trajectories.shift();
  render(true);
}

function trajTraces(traj, t, eps) {
  return [
    {
      type: "scatter3d", mode: "lines",
      x: traj.pts.map((p) => p[0]), y: traj.pts.map((p) => p[1]), z: traj.v.map((v) => v + 2 * eps),
      line: { color: t.traj, width: 7 },
      customdata: traj.ts,
      hovertemplate: "t = %{customdata:.3g}<br>V = %{z:.4g}<extra>trajectory</extra>",
      showlegend: false, name: "trajectory",
    },
    {
      type: "scatter3d", mode: "markers",
      x: [traj.pts[0][0]], y: [traj.pts[0][1]], z: [traj.v[0] + 2 * eps],
      marker: { size: 5, color: t.traj, line: { color: "#fff", width: 1 } },
      hoverinfo: "skip", showlegend: false,
    },
  ];
}

function animateLast(firstIdx) {
  cancelAnimationFrame(S.anim);
  const traj = S.trajectories[S.trajectories.length - 1];
  const t = tok();
  const { eps } = zStats(S.scene);
  const n = traj.pts.length, dur = 1400, start = performance.now();
  const step = (now) => {
    const k = Math.max(2, Math.ceil(n * Math.min(1, (now - start) / dur)));
    Plotly.restyle("plot", {
      x: [traj.pts.slice(0, k).map((p) => p[0])],
      y: [traj.pts.slice(0, k).map((p) => p[1])],
      z: [traj.v.slice(0, k).map((v) => v + 2 * eps)],
    }, [firstIdx]);
    if (k < n) S.anim = requestAnimationFrame(step);
  };
  void t;
  S.anim = requestAnimationFrame(step);
}

/* ── Render ───────────────────────────────────────────────────────────── */

function axisTitles(system) {
  return system.startsWith("ip") ? ["θ", "ω"] : ["x₁", "x₂"];
}

function render(animateNew = false) {
  const scene = S.scene;
  if (!scene || !window.Plotly) return;
  const t = tok();
  const zs = zStats(scene);
  const flat = S.view === "enum" && S.flat;
  const data = [];
  const L = scene.neurons.length;

  if (S.view === "lyap") {
    const f = makeDynamics(scene.system, S.manifest.systems[scene.system]);
    data.push(lieMesh(scene, f, t));
    if ($("opt-zero").checked) { data.push(zeroPlane(scene, t)); data.push(zeroLevel(scene, t, zs.eps * 0.5)); }
    const lift = (v) => v + zs.eps;
    data.push(edgeTrace(scene.edges.filter((e) => e.layer > 0), t.line, 3.5, lift, "hyperplanes"));
    data.push(edgeTrace(scene.edges.filter((e) => e.layer === 0), t.box, 2, lift, "domain"));
    if ($("opt-cex").checked) data.push(...cexTraces(scene, t, zs.eps));
  } else {
    data.push(enumMesh(scene, t, flat));
    const lift = flat ? () => zs.eps : (v) => v + zs.eps;
    data.push(edgeTrace(scene.edges.filter((e) => e.layer === 0), t.box, 2, lift, "domain"));
    for (let l = 1; l <= Math.min(S.layers, L); l++) {
      const segs = scene.edges.filter((e) => e.layer === l);
      data.push(edgeTrace(segs, t.layerLine[l - 1], l === 1 ? 6 : 4, lift,
        `Layer ${l} hyperplanes (${scene.neurons[l - 1]} neurons)`, true));
    }
  }

  let trajStart = data.length;
  if (S.view === "lyap") for (const tr of S.trajectories) data.push(...trajTraces(tr, t, zs.eps));

  const [xt, yt] = axisTitles(scene.system);
  const axis = (title, extra = {}) => ({
    title: { text: title, font: { size: 14, color: t.ink2 } },
    gridcolor: t.hair, zerolinecolor: t.muted, zerolinewidth: 2,
    backgroundcolor: t.bg, showbackground: true, showspikes: false,
    tickfont: { size: 11, color: t.muted }, ...extra,
  });
  const camKey = `${scene.system}|${S.view}|${flat}`;
  if (S.cameraKey !== camKey) { S.camera = null; S.cameraKey = camKey; }
  const defaultCam = flat
    ? { eye: { x: 0, y: 0, z: 2.0 }, up: { x: 0, y: 1, z: 0 }, projection: { type: "orthographic" } }
    : { eye: { x: 1.35, y: -1.55, z: 0.95 }, up: { x: 0, y: 0, z: 1 } };
  const zRange = [zs.lo - zs.span * 0.04, zs.hi + zs.span * 0.04];

  const layout = {
    paper_bgcolor: t.bg,
    font: { family: "system-ui, -apple-system, sans-serif", color: t.ink2 },
    margin: { l: 0, r: 0, t: 0, b: 0 },
    uirevision: camKey,
    scene: {
      xaxis: axis(xt, { range: scene.domain[0] }),
      yaxis: axis(yt, { range: scene.domain[1] }),
      zaxis: flat
        ? axis("", { visible: false, range: [-1, 1] })
        : axis("V(x)", { range: zRange, zerolinecolor: t.ink, zerolinewidth: 4 }),
      aspectmode: "manual",
      aspectratio: flat ? { x: 1, y: 1, z: 0.01 } : { x: 1, y: 1, z: 0.6 },
      camera: S.camera || defaultCam,
      dragmode: flat ? "pan" : "turntable",
    },
    legend: { x: 0.01, y: 0.99, bgcolor: "rgba(0,0,0,0)", font: { size: 12, color: t.ink2 } },
    hoverlabel: { bgcolor: t.bg, bordercolor: t.hair, font: { size: 12, color: t.ink } },
    showlegend: true,
  };

  Plotly.react("plot", data, layout, {
    displaylogo: false,
    responsive: true,
    scrollZoom: true,
    modeBarButtons: [["resetCameraDefault3d", "toImage"]],
    toImageButtonOptions: { filename: `hyperlyve_${S.sceneId}_${S.view}`, scale: 2 },
  });
  $("loading").hidden = true;
  $("clear-traj").hidden = !(S.view === "lyap" && S.trajectories.length);

  if (animateNew && S.trajectories.length) animateLast(trajStart + 2 * (S.trajectories.length - 1));
}

function hookPlot() {
  const el = $("plot");
  el.on("plotly_relayout", (ev) => { if (ev["scene.camera"]) S.camera = ev["scene.camera"]; });
  const armed = () => S.view === "lyap" && $("opt-traj").checked;
  let lastAdd = 0;
  const seedFrom = (ev) => {
    const p = ev.points && ev.points[0];
    if (!p || p.x == null || p.y == null) return false;
    const [[xl, xh], [yl, yh]] = S.scene.domain;
    if (p.x < xl || p.x > xh || p.y < yl || p.y > yh) return false;
    if (performance.now() - lastAdd < 400) return true; // one tap, one seed
    lastAdd = performance.now();
    addTrajectory([p.x, p.y]);
    return true;
  };
  // Plotly's 3D camera swallows touch taps (and only reports clicks it sees
  // mid-press), so on any short, still press we hand the canvas a synthetic
  // mousemove at that spot; Plotly's pick loop then emits a hover for the
  // surface point under the finger, which becomes the seed.
  el.on("plotly_click", (ev) => { if (armed()) seedFrom(ev); });
  let pendingTap = 0;
  el.on("plotly_hover", (ev) => {
    if (pendingTap && performance.now() < pendingTap && armed() && seedFrom(ev)) pendingTap = 0;
  });
  let down = null;
  el.addEventListener("pointerdown", (e) => {
    down = e.button > 0 ? null : { x: e.clientX, y: e.clientY, t: performance.now() };
  }, true);
  el.addEventListener("pointerup", (e) => {
    const d = down;
    down = null;
    if (!d || !armed()) return;
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > 12 || performance.now() - d.t > 600) return;
    const canvas = document.elementFromPoint(e.clientX, e.clientY);
    if (!canvas || canvas.tagName !== "CANVAS") return;
    pendingTap = performance.now() + 700;
    for (const type of ["mousemove", "mousemove"])
      canvas.dispatchEvent(new MouseEvent(type, { clientX: e.clientX, clientY: e.clientY, bubbles: true, buttons: 0 }));
  }, true);
  new ResizeObserver(() => Plotly.Plots.resize(el)).observe(el);
}

/* ── State flow ───────────────────────────────────────────────────────── */

function writeHash() {
  const h = `#${S.system}/${S.vkind}/${S.view}`;
  if (location.hash !== h) history.replaceState(null, "", h);
}

function readHash() {
  const [sys, vk, view] = location.hash.slice(1).split("/");
  if (sys && S.manifest.systems[sys]) S.system = sys;
  if (vk && vkindsFor(S.system).includes(vk)) S.vkind = vk;
  if (view === "lyap" || view === "enum") S.view = view;
}

async function update() {
  setSeg($("sys-seg"), S.system);
  setSeg($("view-seg"), S.view);
  buildVSeg();
  $("lyap-opts").hidden = S.view !== "lyap";
  $("enum-opts").hidden = S.view !== "enum";
  updateHint();
  writeHash();
  const id = sceneId(S.system, S.vkind);
  if (id !== S.sceneId) {
    $("loading").hidden = false;
    const scene = await loadScene(id);
    if (sceneId(S.system, S.vkind) !== id) return; // superseded by a newer tap
    if (S.scene && S.scene.system !== scene.system) S.trajectories = [];
    else if (S.scene) {
      // same dynamics, new V: re-lift the trajectories onto the new surface
      const V = makeV(scene.net);
      for (const tr of S.trajectories) tr.v = tr.pts.map(V);
    }
    S.scene = scene;
    S.sceneId = id;
  }
  buildLayerSeg(S.scene);
  renderInfo(S.scene);
  render();
}

async function main() {
  try {
    S.manifest = await getJSON("data/manifest.json");
  } catch (e) {
    $("loading").textContent = `Could not load data: ${e.message}`;
    return;
  }
  buildControls();
  readHash();
  await new Promise((r) => (window.Plotly ? r() : window.addEventListener("load", r, { once: true })));
  await update();
  hookPlot();
  darkQuery.addEventListener("change", () => { renderInfo(S.scene); render(); });
  window.addEventListener("hashchange", () => { readHash(); update(); });
}

main();
