# hyperlyve.github.io

A static, touch-friendly explorer for **Hyperlyve**: exact hyperplane-arrangement
verification of ReLU neural Lyapunov functions. Live at
<https://hyperlyve.github.io/>.

Pick a system (cubic, AKP, inverted pendulum with an NN or an LQR controller)
and a candidate *V* (CPA quadratic, a deliberately broken quadratic, a
mid-training CEGIS iterate, a valid certificate). There are two views:

- **Lyapunov check**: *V* as a 3D surface. Black lines are the network's
  hyperplanes, color is dV/dt = ∇V·f (blue is decreasing, red is a
  violation), the translucent *V* = 0 plane shows positivity, and the
  verifier's counterexamples can be switched on and off. Tap the surface to
  integrate a trajectory in the browser.
- **Enumeration**: the regions the enumerator finds. Hue shows the layer-1
  region, shade shows the layer-2 region inside it, and each line is colored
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
| `tools/checkpoints/` | networks trained for this site (cubic CEGIS iterate, LQR pendulum) |
| `tools/check_js.mjs` | checks `model.js` against the torch values stored in each scene |

## Rebuilding the data

You need the private `hyperlyve` checkout and `26TNNLS` (paper checkpoints and
the pendulum NN controller) next to this repo, or set `HYPERLYVE_DIR` and
`TNNLS_DIR`:

```bash
/opt/miniconda3/envs/hyp/bin/python tools/build_data.py
node tools/check_js.mjs
```

The full build takes about 90 s. Most of that is LiRPA on the cubic system.
The cubic system uses a hole of 0.01 (the default is 1e-6) because
dV/dt ~ −|x|³ is too flat at the origin for the LiRPA budget.

The two networks trained for this site came from:

```bash
hyperlyve lyapunov train tools/problems.py system=ip_lqr v=net --seed 1 --max-workers 4
# -> iter_1.pt (7 cex) and passed.pt (iteration 8)
hyperlyve lyapunov train tools/problems.py system=cubic v=net hole=0.01 --seed 1 \
    --max-workers 4 --epochs-per-round 3 --polish-rounds 0
# -> iter_1.pt (18 cex). The undertrained bootstrap leaves a visible failing iterate;
#    with default settings the cubic run verifies on its first iteration.
```

## Local preview

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

## Deployment

`.github/workflows/pages.yml` runs on every push to `main`. It checks the JS
model, then publishes `index.html`, `assets/` and `data/` to GitHub Pages.
Hyperlyve itself never runs in CI. To use the workflow, set **Settings → Pages →
Build and deployment → Source** to **GitHub Actions**.
