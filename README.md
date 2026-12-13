# hyperlyve.github.io

A static, touch-friendly explorer for **Hyperlyve**: exact hyperplane-arrangement
verification of ReLU neural Lyapunov functions. Live at
<https://hyperlyve.github.io/>.

Pick a system (cubic, AKP, reversed Van der Pol, inverted pendulum with an
NN controller) and a candidate *V* (CPA quadratic, a deliberately broken
quadratic, a mid-training CEGIS iterate, a valid 2-layer certificate, and a
valid 3-layer one where the third layer adds structure). There are two views:

- **Lyapunov check**: *V* as a 3D surface. Black lines are the network's
  hyperplanes, color is dV/dt = ∇V·f (blue is decreasing, red is a
  violation), the translucent *V* = 0 plane shows positivity, and the
  verifier's counterexamples can be switched on and off. Tap the surface to
  integrate a trajectory in the browser.
- **Enumeration**: the regions the enumerator finds. Hue shows the layer-1
  region, shade tells apart the regions the deepest shown layer cuts it into, and each line is colored
  by the layer its neuron belongs to. You can also flatten the view onto the
  input plane.

## Layout

| path | what |
|---|---|
| `index.html`, `assets/` | the page (vanilla JS, vendored Plotly 2.35.2 gl3d bundle) |
| `assets/model.js` | V network, closed-loop dynamics and RK4, all client-side |
| `data/` | precomputed scenes (`<system>__<v>.json`) and `manifest.json` |
| `tools/problems.py` | Hyperlyve problem file for every system and analytic V |
| `tools/build_data.py` | enumerates and verifies every scene, then writes `data/` |
| `tools/checkpoints/` | networks trained for this site (cubic CEGIS iterate, Van der Pol, 3-layer certificates) |
| `tools/check_js.mjs` | checks `model.js` against the torch values stored in each scene |

## Rebuilding the data

You need the private `hyperlyve` checkout and `26TNNLS` (paper checkpoints and
the pendulum NN controller) next to this repo, or set `HYPERLYVE_DIR` and
`TNNLS_DIR`:

```bash
/opt/miniconda3/envs/hyp/bin/python tools/build_data.py
node tools/check_js.mjs
```

The full build takes about 2.5 minutes. Most of that is LiRPA on the cubic system.
The cubic system uses a hole of 0.01 (the default is 1e-6) because
dV/dt ~ −|x|³ is too flat at the origin for the LiRPA budget.

The networks trained for this site (`hyperlyve lyapunov train tools/problems.py
... --seed 1`) came from:

| checkpoint | problem args | notes |
|---|---|---|
| `cubic_2L8_iter1.pt` | `system=cubic v=net hole=0.01 --epochs-per-round 3 --polish-rounds 0` | iteration 1, 18 cex. The undertrained bootstrap leaves a failing iterate; with default settings cubic verifies on its first iteration |
| `vdp_2L8_iter2.pt`, `vdp_2L8_passed.pt` | `system=vdp v=net` | iteration 2 (7 cex); verified at iteration 9 |
| `cubic_3L8_passed.pt` | `system=cubic v=net layers=3 hole=0.01` | verified at iteration 1 |
| `akp_3L8_passed.pt` | `system=akp v=net layers=3` | verified at iteration 1 |
| `ip_nn_3L8_passed.pt` | `system=ip_nn v=net layers=3 --controller .../inverted_pendulum_nn_controller.pt` | verified at iteration 6 |

Van der Pol has no 3-layer option: on its ±0.8 box every 3-layer net trained
there had a third layer that cut at most one extra region. At ±1.0 a 2×8 net
did not verify within 30 iterations; at ±1.2 the box leaves the region of
attraction.

## Local preview

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

## Deployment

`.github/workflows/pages.yml` runs on every push to `main`. It checks the JS
model, then publishes `index.html`, `assets/` and `data/` to GitHub Pages.
Hyperlyve itself never runs in CI. To use the workflow, set **Settings → Pages →
Build and deployment → Source** to **GitHub Actions**.
