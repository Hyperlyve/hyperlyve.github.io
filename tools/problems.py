"""Hyperlyve problem file for every (system, V) pair the static site shows.

    make_config(system="cubic"|"akp"|"ip_nn"|"ip_lqr", v="quad"|"badquad"|"net")

``v="quad"`` / ``v="badquad"`` build the analytic CPA quadratic network
(the axis-aligned ReLU grid of hyperlyve's ``examples/quad_cube.py``, scaled
per axis to the domain) and its deliberately corrupted variant
(``figures/bad_quad.py``: one output weight sign-flipped and tripled, its
threshold shifted).  ``v="net"`` builds a plain random 2x8 ReLU net for a
trained checkpoint to be loaded into.

The inverted pendulum (state (theta, theta_dot), theta from upright) comes in
two closed loops with identical plant parameters:

* ``ip_nn``: the paper's feedback-linearizing tanh-NN controller
  (26TNNLS ``systems/inverted_pendulum_nn_dynamics.py``; pass its weights,
  ``systems/inverted_pendulum_nn_controller.pt``, with ``--controller``).
* ``ip_lqr``: u = -K x with K the LQR gain of the linearization at the origin
  (Q = diag(16, 4), R = 1/(m l^2)^2, closed-loop poles about -2.05 +- 0.50j,
  comparable to the NN loop's -2, -2).  Gravity is *not* cancelled, so the
  closed loop stays nonlinear.
"""

import math

import torch
from torch import nn

from hyperlyve.lyapunov import ProblemConfig

M, LENGTH, BETA, GRAVITY = 5.0, 5.0, 1.0, 9.81
# LQR gain for A = [[0, 1], [g/l, -beta/(m l^2)]], B = [[0], [1/(m l^2)]],
# Q = diag(16, 4), R = 1/(m l^2)^2 (see tools/build_data.py:lqr_gain, which
# recomputes and asserts it).
LQR_K = (802.15893555, 511.87496906)


class Cubic(nn.Module):
    """dx = -x^3 (componentwise)."""

    def forward(self, x):
        return -(x**3)


class AKP(nn.Module):
    """Ahmadi-Krstic-Parrilo: dx1 = -x1 + x1 x2, dx2 = -x2."""

    def forward(self, x):
        x0, x1 = x[:, 0], x[:, 1]
        return torch.stack([-x0 + x0 * x1, -x1], dim=1)


class InvertedPendulum(nn.Module):
    """theta_ddot = (m g l sin(theta) - beta theta_dot + u) / (m l^2).

    Copied from 26TNNLS ``systems/inverted_pendulum_nn_dynamics.py`` (classes
    must live in this file so spawned workers can unpickle them).
    """

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        theta, omega, u = z[..., 0:1], z[..., 1:2], z[..., 2:3]
        alpha = (M * GRAVITY * LENGTH * torch.sin(theta) - BETA * omega + u) / (
            M * LENGTH**2
        )
        return torch.cat([omega, alpha], dim=-1)


class ControlNet(nn.Module):
    """2-6-6-1 tanh feedback-linearizing controller, shifted so u(0) = 0.

    Same module as 26TNNLS ``systems/inverted_pendulum_nn_dynamics.py`` (so
    ``inverted_pendulum_nn_controller.pt``'s net.0/.2/.4 keys load).
    """

    def __init__(self, hidden: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        ).double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) - self.net(torch.zeros_like(x))


class LinearController(nn.Module):
    """u = -K x (smooth, so the closed loop stays C1)."""

    def __init__(self, k):
        super().__init__()
        self.register_buffer("k", torch.tensor([k], dtype=torch.float64))

    def forward(self, x):
        return -(x @ self.k.T)


class QuadraticGrid(nn.Sequential):
    """CPA approximation of sum_d (x_d / L_d)^2 * L_max^2 on a per-axis grid.

    Same construction as hyperlyve ``examples/quad_cube.py`` (hidden = 8:
    2 kinks per half-axis, at 0 and L_d/2), with each axis scaled to its own
    half-width L_d so non-square domains get the same grid.
    """

    def __init__(self, half_widths, hidden: int = 8):
        super().__init__(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.double()
        per_dim = hidden // 2
        n_side = per_dim // 2
        scale = max(half_widths)
        with torch.no_grad():
            w1 = torch.zeros(hidden, 2, dtype=torch.float64)
            b1 = torch.zeros(hidden, dtype=torch.float64)
            w2 = torch.zeros(1, hidden, dtype=torch.float64)
            for d, L in enumerate(half_widths):
                dt = L / n_side
                # slope increments of (x * scale / L)^2 in x
                gain = (scale / L) ** 2
                for i in range(n_side):
                    slope = (dt if i == 0 else 2 * dt) * gain
                    for sign, idx in ((1.0, d * per_dim + i), (-1.0, d * per_dim + n_side + i)):
                        w1[idx, d] = sign
                        b1[idx] = -i * dt
                        w2[0, idx] = slope
            self[0].weight.copy_(w1)
            self[0].bias.copy_(b1)
            self[2].weight.copy_(w2)
            self[2].bias.zero_()


def corrupt(net: QuadraticGrid, half_widths) -> QuadraticGrid:
    """figures/bad_quad.py's corruption, with its threshold shift scaled to L."""
    with torch.no_grad():
        idx = 1  # second neuron on the positive side of x1
        net[2].weight[0, idx] *= -3.0
        net[0].bias[idx] -= half_widths[0] / 10.0
    return net


def _system(system: str):
    """(domain [[lo, hi], [lo, hi]], dynamics module, controller or None)."""
    if system == "cubic":
        return [[-10.0, 10.0]] * 2, Cubic(), None
    if system == "akp":
        return [[-10.0, 10.0]] * 2, AKP(), None
    if system in ("ip_nn", "ip_lqr"):
        # same 0.9 * [pi/2, 3] box the paper's IP-NN networks were trained on
        dom = [[-0.9 * math.pi / 2, 0.9 * math.pi / 2], [-2.7, 2.7]]
        ctrl = ControlNet(6) if system == "ip_nn" else LinearController(LQR_K)
        return dom, InvertedPendulum(), ctrl
    raise ValueError(f"unknown system {system!r}")


def make_config(
    system: str = "cubic", v: str = "quad", hole: float = 1e-6
) -> ProblemConfig:
    dom, dyn, ctrl = _system(system)
    half = [d[1] for d in dom]
    torch.manual_seed(0)
    if v == "quad":
        lyap, neurons = QuadraticGrid(half), [8]
    elif v == "badquad":
        lyap, neurons = corrupt(QuadraticGrid(half), half), [8]
    elif v == "net":
        lyap, neurons = None, [8, 8]
    else:
        raise ValueError(f"unknown v {v!r}")
    return ProblemConfig(
        dims=2,
        neurons=neurons,
        domain=torch.tensor(dom, dtype=torch.float64),
        dynamics=dyn,
        controller=ctrl,
        lyap_net=lyap,
        hole=hole,
    )


config = make_config()
