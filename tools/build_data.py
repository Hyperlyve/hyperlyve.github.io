"""Precompute every scene the static site shows (run locally, never in CI).

    /opt/miniconda3/envs/hyp/bin/python tools/build_data.py

For each (system, V) pair this enumerates the ReLU network's hyperplane
arrangement and runs the problem's real per-cell verifier (Hyperlyve's
default LiRPA backend) on every final-layer cell, exactly like Hyperlyve's
local webapp (``webapp/server.py``, whose helpers are reused here).  The
results go to ``data/<system>__<v>.json`` plus ``data/manifest.json``.

Needs the private ``hyperlyve`` checkout (``$HYPERLYVE_DIR``, default
``~/Code/hyperlyve``) and, for the paper's trained networks and the pendulum
NN controller, ``26TNNLS`` (``$TNNLS_DIR``, default ``~/Code/26TNNLS``).
Networks trained just for this site live in ``tools/checkpoints/``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent
HYP = Path(os.environ.get("HYPERLYVE_DIR", Path.home() / "Code" / "hyperlyve"))
TNNLS = Path(os.environ.get("TNNLS_DIR", Path.home() / "Code" / "26TNNLS"))
sys.path.insert(0, str(HYP))
sys.path.insert(0, str(HYP / "webapp"))

# webapp.server applies Hyperlyve's thread discipline before numpy/torch load.
import server as W  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import torch  # noqa: E402

from hyperlyve import api  # noqa: E402
from hyperlyve.hyperplane import HyperConfig  # noqa: E402
from hyperlyve.lyapunov import build_problem, check_origin  # noqa: E402

PROBLEM = SITE / "tools" / "problems.py"
CKPT = SITE / "tools" / "checkpoints"
OUT = SITE / "data"
NN_CTRL = TNNLS / "systems" / "inverted_pendulum_nn_controller.pt"

SYSTEMS = {
    "cubic": {
        "label": "Cubic",
        "equation": "x₁′ = −x₁³,  x₂′ = −x₂³",
        "about": "A decoupled cubic decay. Every trajectory converges to the "
        "origin, but slowly near it (the linearization is zero).",
        "hole": 1e-2,
    },
    "akp": {
        "label": "AKP",
        "equation": "x₁′ = −x₁ + x₁x₂,  x₂′ = −x₂",
        "about": "Ahmadi–Krstic–Parrilo (2011): globally asymptotically "
        "stable, yet provably has no polynomial Lyapunov function.",
        "hole": 1e-6,
    },
    "ip_nn": {
        "label": "IP · NN control",
        "equation": "θ′ = ω,  ω′ = (mgl sin θ − βω + u)/(ml²),  u = NN(θ, ω)",
        "about": "Inverted pendulum (θ from upright) closed with a 2-6-6-1 "
        "tanh network trained to imitate feedback linearization.",
        "hole": 1e-6,
    },
    "ip_lqr": {
        "label": "IP · LQR",
        "equation": "θ′ = ω,  ω′ = (mgl sin θ − βω + u)/(ml²),  u = −K·(θ, ω)",
        "about": "Same pendulum closed with an LQR gain from its "
        "linearization. Gravity is not cancelled, so the loop differs from "
        "the NN one enough that the NN loop's certificate fails here.",
        "hole": 1e-6,
    },
}

VKINDS = {
    "quad": "CPA quadratic",
    "badquad": "CPA bad quadratic",
    "cegis": "CEGIS iteration",
    "valid": "Valid",
}


def T(rel: str) -> Path:
    return TNNLS / rel


# (system, v) -> (problem v= arg, checkpoint or None, provenance note)
SCENES: dict[tuple[str, str], tuple[str, Path | None, str]] = {}
for s in SYSTEMS:
    SCENES[(s, "quad")] = (
        "quad",
        None,
        "Analytic ReLU grid (8 neurons, kinks at 0 and ±L/2 per axis) "
        "interpolating a quadratic.",
    )
    SCENES[(s, "badquad")] = (
        "badquad",
        None,
        "The CPA quadratic with one output weight sign-flipped and tripled "
        "and its kink shifted, so V dips below zero.",
    )
SCENES[("cubic", "cegis")] = (
    "net",
    CKPT / "cubic_2L8_iter1.pt",
    "Iteration 1 of a CEGIS run (2×8 ReLU, seed 1, undertrained bootstrap), "
    "before it was retrained on its counterexamples.",
)
SCENES[("akp", "cegis")] = (
    "net",
    T("models/cpa_invalid/akp2L08_b10_iter1.pt"),
    "Iteration 1 of the paper's seeded AKP CEGIS run (2×8 ReLU), rejected "
    "by the verifier.",
)
SCENES[("akp", "valid")] = (
    "net",
    T("models/cpa_lyapunov/linf_cpu/akp10_2L8_w8_1.pt"),
    "The paper's CEGIS-trained 2×8 ReLU certificate.",
)
SCENES[("ip_nn", "cegis")] = (
    "net",
    T("models/cpa_invalid/PNN_2L_8H_iter1.pt"),
    "Iteration 1 of the paper's seeded IP-NN CEGIS run (2×8 ReLU), rejected "
    "by the verifier.",
)
SCENES[("ip_nn", "valid")] = (
    "net",
    T("models/cpa_lyapunov/linf_cpu/PNN_2L_8H_63w_1.pt"),
    "The paper's CEGIS-trained 2×8 ReLU certificate.",
)
SCENES[("ip_lqr", "cegis")] = (
    "net",
    CKPT / "ip_lqr_2L8_iter1.pt",
    "Iteration 1 of a CEGIS run on the LQR loop (2×8 ReLU, seed 1).",
)
SCENES[("ip_lqr", "valid")] = (
    "net",
    CKPT / "ip_lqr_2L8_passed.pt",
    "CEGIS-trained 2×8 ReLU certificate for the LQR loop (seed 1).",
)
# Cubic needs no trained certificate: the CPA quadratic already verifies.
ALIASES = {("cubic", "valid"): ("cubic", "quad")}
# Shown alongside a scene: the same V on the other closed loop.
CROSS = {
    ("ip_lqr", "nnvalid"): (
        "net",
        T("models/cpa_lyapunov/linf_cpu/PNN_2L_8H_63w_1.pt"),
        "The IP-NN loop's valid certificate, checked against the LQR loop.",
    )
}
VKINDS_EXTRA = {"nnvalid": "NN-loop valid V"}


def lqr_gain() -> np.ndarray:
    m = ell = 5.0
    beta, g = 1.0, 9.81
    inertia = m * ell * ell
    A = np.array([[0.0, 1.0], [g / ell, -beta / inertia]])
    B = np.array([[0.0], [1.0 / inertia]])
    Q, R = np.diag([16.0, 4.0]), np.array([[1.0 / inertia**2]])
    P = sla.solve_continuous_are(A, B, Q, R)
    return (np.linalg.solve(R, B.T @ P)).reshape(-1)


def g6(x: float) -> float:
    return float(f"{x:.6g}")


def pts(a) -> list:
    return [[g6(p[0]), g6(p[1])] for p in np.asarray(a)]


def seg_dist(p, a, b) -> float:
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-300), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def on_boundary(p, poly, tol) -> bool:
    n = len(poly)
    return any(seg_dist(p, poly[i], poly[(i + 1) % n]) < tol for i in range(n))


def adjacent(pa, pb, tol) -> bool:
    for P, Q in ((pa, pb), (pb, pa)):
        n = len(P)
        for i in range(n):
            mid = 0.5 * (P[i] + P[(i + 1) % n])
            if on_boundary(mid, Q, tol):
                return True
    return False


def greedy_color(
    polys: list[np.ndarray], tol: float, palette: int = 8
) -> list[int]:
    """Map coloring: adjacent cells get different color indices."""
    n = len(polys)
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if adjacent(polys[i], polys[j], tol):
                adj[i].add(j)
                adj[j].add(i)
    # Greedy, but among the free colors take the least used one, so the
    # picture uses the whole palette instead of the minimal 2-3 colors.
    color = [-1] * n
    count = Counter()
    for i in sorted(range(n), key=lambda k: -len(adj[k])):
        used = {color[j] for j in adj[i]}
        free = [c for c in range(palette) if c not in used] or [
            max(used) + 1
        ]
        c = min(free, key=lambda c: (count[c], c))
        color[i] = c
        count[c] += 1
    return color


def net_weights(net: torch.nn.Sequential) -> list[dict]:
    lins = [m for m in net if isinstance(m, torch.nn.Linear)]
    return [
        {
            "W": lin.weight.detach().double().numpy().tolist(),
            "b": lin.bias.detach().double().numpy().tolist()
            if lin.bias is not None
            else [0.0] * lin.out_features,
        }
        for lin in lins
    ]


def load(system: str, varg: str, ckpt: Path | None):
    hole = SYSTEMS[system]["hole"]
    cfg = api.load_problem_config(
        str(PROBLEM), {"system": system, "v": varg, "hole": hole}
    )
    problem = build_problem(cfg)
    if ckpt is not None:
        api.load_checkpoint_weights(problem, str(ckpt))  # V only, never the controller
    if system == "ip_nn":
        api.load_controller_weights(problem, str(NN_CTRL))
    problem.lyap_net.eval()
    problem.dynamics.eval()
    return problem


def build_scene(system: str, vkind: str, varg: str, ckpt: Path | None, note: str):
    problem = load(system, varg, ckpt)
    net = problem.lyap_net
    region = problem.domain.detach().double().numpy()
    hole = float(problem.hole)
    config = HyperConfig(dims=2, neurons=problem.neurons, hole=hole)
    L = config.num_layers
    span = float(np.max(region[:, 1] - region[:, 0]))
    tol = 1e-7 * span

    lins = [m for m in net if isinstance(m, torch.nn.Linear)]
    W_out = lins[-1].weight.detach().double().numpy().flatten()
    hidden = [
        (lin.weight.detach().double().numpy(), lin.bias.detach().double().numpy())
        for lin in lins[:-1]
    ]

    t0 = time.perf_counter()
    chains = list(W.iter_final_chains(net, region, config))
    t_enum = time.perf_counter() - t0

    # Unique ancestor cells per layer, keyed by activation prefix.
    layer_keys: list[dict[tuple, int]] = [dict() for _ in range(L)]
    layer_polys: list[list[np.ndarray]] = [[] for _ in range(L)]
    cell_ids = []
    for chain in chains:
        ids = []
        for d in range(L):
            key = tuple(c.activation for c in chain[: d + 1])
            if key not in layer_keys[d]:
                layer_keys[d][key] = len(layer_polys[d])
                poly = (
                    chain[d].vertices if d == L - 1 else chain[d].compute_vertices()
                )
                layer_polys[d].append(W.ordered_polygon(np.asarray(poly)))
            ids.append(layer_keys[d][key])
        cell_ids.append(ids)

    # Map colorings: layer-1 cells globally; deeper cells among their siblings
    # (same parent), so a shade only has to differ from its neighbors inside
    # one parent region.
    colors: list[list[int]] = [greedy_color(layer_polys[0], tol)]
    for d in range(1, L):
        col = [0] * len(layer_polys[d])
        parent_of = {}
        for ids in cell_ids:
            parent_of[ids[d]] = ids[d - 1]
        by_parent: dict[int, list[int]] = {}
        for child, par in parent_of.items():
            by_parent.setdefault(par, []).append(child)
        for kids in by_parent.values():
            sub = greedy_color([layer_polys[d][k] for k in kids], tol, palette=3)
            for k, c in zip(kids, sub):
                col[k] = c
        colors.append(col)

    # Verify every final cell with the problem's own backend.
    t0 = time.perf_counter()
    cells, cex = [], []
    errors = 0
    for idx, chain in enumerate(chains):
        final = chain[-1]
        verts = W.ordered_polygon(final.vertices)
        v = W.eval_v(net, verts)
        grad = W.chain_full_grad(chain, hidden, W_out)
        try:
            res = problem.final_verify(final, net, problem.dynamics, hole)
            for c in res.counterexamples:
                p = np.asarray(c.point, dtype=np.float64).reshape(-1)
                cex.append(
                    {
                        "type": c.type,
                        "point": [g6(p[0]), g6(p[1])],
                        "value": g6(float(c.value)),
                        "v": g6(float(W.eval_v(net, p[None, :])[0])),
                        "cell": idx,
                    }
                )
        except Exception as e:  # noqa: BLE001 — counted, surfaced as ERROR
            errors += 1
            print(f"  verify failed on cell {idx}: {e!r}")
        cells.append(
            {
                "verts": pts(verts),
                "v": [g6(z) for z in v],
                "grad": [float(grad[0]), float(grad[1])],
                "ids": cell_ids[idx],
                "col": [colors[d][cell_ids[idx][d]] for d in range(L)],
            }
        )
    t_ver = time.perf_counter() - t0

    origin = check_origin(net)
    if origin.counterexamples:
        oc = origin.counterexamples[0]
        cex.append(
            {
                "type": "origin",
                "point": [0.0, 0.0],
                "value": g6(float(oc.value)),
                "v": g6(float(oc.value)),
                "cell": -1,
            }
        )

    # Hyperplane segments: dedupe final-cell edges, attribute each to the
    # shallowest layer whose ancestor-cell boundary contains it (0 = domain box).
    edges: dict[tuple, dict] = {}
    for chain, ids in zip(chains, cell_ids):
        poly = layer_polys[L - 1][ids[L - 1]]
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            key = tuple(sorted([tuple(np.round(a, 7)), tuple(np.round(b, 7))]))
            if key in edges:
                continue
            mid = 0.5 * (a + b)
            on_box = any(
                abs(a[k] - region[k, j]) < tol and abs(b[k] - region[k, j]) < tol
                for k in range(2)
                for j in range(2)
            )
            layer = 0
            if not on_box:
                layer = L
                for d in range(L - 1):
                    if on_boundary(mid, layer_polys[d][ids[d]], tol):
                        layer = d + 1
                        break
            ab = np.vstack([a, b])
            edges[key] = {
                "a": pts(ab)[0],
                "b": pts(ab)[1],
                "va": g6(float(W.eval_v(net, a[None, :])[0])),
                "vb": g6(float(W.eval_v(net, b[None, :])[0])),
                "layer": layer,
            }

    n_viol = sum(1 for c in cex if not c["type"].endswith("_unverified"))
    n_unv = sum(1 for c in cex if c["type"].endswith("_unverified"))
    verdict = (
        "ERROR"
        if errors
        else "INVALID"
        if n_viol
        else "UNVERIFIED"
        if n_unv
        else "VERIFIED"
    )

    # Consistency samples for tools/check_js.mjs (JS f and V vs. torch).
    rng = np.random.default_rng(0)
    xs = rng.uniform(region[:, 0], region[:, 1], size=(40, 2))
    check = {
        "x": xs.tolist(),
        "f": W.eval_f(problem.dynamics, xs).tolist(),
        "v": W.eval_v(net, xs).tolist(),
    }

    return {
        "system": system,
        "vkind": vkind,
        "note": note,
        "checkpoint": ckpt.name if ckpt else None,
        "domain": region.tolist(),
        "hole": hole,
        "neurons": list(problem.neurons),
        "net": net_weights(net),
        "verdict": verdict,
        "n_cells": len(chains),
        "layer_cells": [len(p) for p in layer_polys],
        "n_violations": n_viol,
        "n_unverified": n_unv,
        "cex_types": dict(Counter(c["type"] for c in cex)),
        "t_enum": round(t_enum, 3),
        "t_verify": round(t_ver, 3),
        "cells": cells,
        "edges": list(edges.values()),
        "cex": cex,
        "check": check,
    }


def system_params(system: str) -> dict:
    out = {k: v for k, v in SYSTEMS[system].items()}
    if system in ("ip_nn", "ip_lqr"):
        out["pendulum"] = {"m": 5.0, "l": 5.0, "beta": 1.0, "g": 9.81}
    if system == "ip_nn":
        problem = load("ip_nn", "quad", None)
        out["controller"] = net_weights(problem.controller.net)
    if system == "ip_lqr":
        K = lqr_gain()
        from importlib import util

        spec = util.spec_from_file_location("site_problems", PROBLEM)
        mod = util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert np.allclose(K, mod.LQR_K, rtol=1e-8), (K, mod.LQR_K)
        out["K"] = list(mod.LQR_K)  # the exact gain the verifier saw
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    manifest = {
        "generated": time.strftime("%Y-%m-%d"),
        "systems": {s: system_params(s) for s in SYSTEMS},
        "vkinds": {**VKINDS, **VKINDS_EXTRA},
        "scenes": {},
        "aliases": {f"{a}__{b}": f"{c}__{d}" for (a, b), (c, d) in ALIASES.items()},
    }
    jobs = {**SCENES, **CROSS}
    for (system, vkind), (varg, ckpt, note) in jobs.items():
        sid = f"{system}__{vkind}"
        t0 = time.perf_counter()
        scene = build_scene(system, vkind, varg, ckpt, note)
        (OUT / f"{sid}.json").write_text(json.dumps(scene, separators=(",", ":")))
        manifest["scenes"][sid] = {
            "verdict": scene["verdict"],
            "n_cells": scene["n_cells"],
            "n_violations": scene["n_violations"],
        }
        print(
            f"{sid:22s} {scene['verdict']:10s} cells={scene['n_cells']:4d} "
            f"layers={scene['layer_cells']} cex={scene['cex_types']} "
            f"({time.perf_counter() - t0:.1f}s)"
        )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
