// Client-side math: the ReLU Lyapunov network V, the closed-loop vector
// fields f, and an RK4 integrator for trajectories.  Everything here mirrors
// tools/problems.py; tools/check_js.mjs checks it against the torch values
// stored in each scene's `check` block.

/** Forward pass of a ReLU MLP given [{W, b}, ...] (last layer linear). */
export function makeV(net) {
  return (x) => {
    let h = x;
    for (let l = 0; l < net.length; l++) {
      const { W, b } = net[l];
      const out = new Array(W.length);
      for (let i = 0; i < W.length; i++) {
        let s = b[i];
        for (let j = 0; j < h.length; j++) s += W[i][j] * h[j];
        out[i] = l < net.length - 1 ? Math.max(0, s) : s;
      }
      h = out;
    }
    return h[0];
  };
}

function tanhMLP(net) {
  return (x) => {
    let h = x;
    for (let l = 0; l < net.length; l++) {
      const { W, b } = net[l];
      const out = new Array(W.length);
      for (let i = 0; i < W.length; i++) {
        let s = b[i];
        for (let j = 0; j < h.length; j++) s += W[i][j] * h[j];
        out[i] = l < net.length - 1 ? Math.tanh(s) : s;
      }
      h = out;
    }
    return h[0];
  };
}

/** Closed-loop vector field f(x) for a system entry of manifest.json. */
export function makeDynamics(id, sys) {
  if (id === "cubic") return ([a, b]) => [-(a ** 3), -(b ** 3)];
  if (id === "akp") return ([a, b]) => [-a + a * b, -b];
  const { m, l, beta, g } = sys.pendulum;
  let u;
  if (id === "ip_nn") {
    const net = tanhMLP(sys.controller);
    const u0 = net([0, 0]);
    u = (x) => net(x) - u0;
  } else if (id === "ip_lqr") {
    const [k1, k2] = sys.K;
    u = ([a, b]) => -(k1 * a + k2 * b);
  } else {
    throw new Error(`unknown system ${id}`);
  }
  return (x) => {
    const [th, om] = x;
    return [om, (m * g * l * Math.sin(th) - beta * om + u(x)) / (m * l * l)];
  };
}

/** RK4 from x0 until it leaves the domain, converges, or runs out of steps.
 *  Step size adapts so each step moves ~0.4% of the domain span. */
export function integrate(f, x0, domain, { maxSteps = 6000 } = {}) {
  const [[xl, xh], [yl, yh]] = domain;
  const span = Math.max(xh - xl, yh - yl);
  const sx = xh - xl, sy = yh - yl;
  const pts = [x0.slice()];
  let x = x0.slice();
  let t = 0;
  const ts = [0];
  let status = "max_steps";
  const add = (p, q, h) => [p[0] + h * q[0], p[1] + h * q[1]];
  for (let i = 0; i < maxSteps; i++) {
    const fx = f(x);
    const speed = Math.hypot(fx[0] / sx, fx[1] / sy);
    if (!(speed > 1e-12)) { status = "converged"; break; }
    const h = Math.min(0.004 / speed, 0.5);
    const k1 = fx;
    const k2 = f(add(x, k1, h / 2));
    const k3 = f(add(x, k2, h / 2));
    const k4 = f(add(x, k3, h));
    const nx = [
      x[0] + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
      x[1] + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
    ];
    if (!Number.isFinite(nx[0]) || !Number.isFinite(nx[1])) { status = "diverged"; break; }
    t += h;
    if (nx[0] < xl || nx[0] > xh || nx[1] < yl || nx[1] > yh) {
      // clip the final segment to the domain edge
      let s = 1;
      for (const [p, q, lo, hi] of [[x[0], nx[0], xl, xh], [x[1], nx[1], yl, yh]]) {
        if (q < lo) s = Math.min(s, (lo - p) / (q - p));
        if (q > hi) s = Math.min(s, (hi - p) / (q - p));
      }
      pts.push([x[0] + s * (nx[0] - x[0]), x[1] + s * (nx[1] - x[1])]);
      ts.push(t);
      status = "left_domain";
      break;
    }
    x = nx;
    pts.push(x);
    ts.push(t);
    if (Math.hypot(x[0] / sx, x[1] / sy) < 2e-3) { status = "converged"; break; }
  }
  return { pts, ts, status, span };
}
