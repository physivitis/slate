"""
SLATE correctness test harness (CPU, runs anywhere).

Mechanism-correctness checks for the SLATE package. These confirm the
implementation does what it claims MATHEMATICALLY. They are unit tests,
not scientific validation: they verify the linear-algebra-level properties
that hold regardless of scale.

Run:  pytest tests/test_correctness.py -v
What these prove:
  - SVD projection enforces sigma_1(G) <= 1 to machine precision
  - A spectrally-constrained operator does not increase entropy (DPI)
  - The stochastic eigenvalue estimator returns finite, sane values

What these do NOT prove:
  - Anything about production scale, quality, or advantage. That requires
    the GPU experiments in the production validation protocol.
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch
import torch.nn as nn

from slate.lyapunov import stochastic_eigenvalue
from slate.spectral import measure_sigma1, project_to_unit_ball
from slate.utils import gaussian_entropy, spectral_entropy


@pytest.fixture(autouse=True)
def fixed_seed():
    """Reseed before every test so no test depends on another's random draws."""
    torch.manual_seed(0)


# ---- Test 1: SVD projection enforces the spectral constraint ----

@pytest.fixture(scope="module")
def projected_layers():
    """Eight deliberately inflated layers, measured before and after projection."""
    torch.manual_seed(0)
    layers = []
    for i in range(8):
        lin = nn.Linear(64, 64, bias=False)
        with torch.no_grad():
            lin.weight.mul_(3.0)  # deliberately inflate so sigma_1 >> 1
        layers.append((f"layer{i}", lin))

    before = max(s for _, s in measure_sigma1(layers))
    project_to_unit_ball(layers, target_max=1.0)
    after = measure_sigma1(layers)
    return before, after


def test_sigma1_is_inflated_before_projection(projected_layers):
    before, _ = projected_layers
    assert before > 2.0, f"max sigma_1 = {before:.3f}"


def test_sigma1_at_most_one_after_projection(projected_layers):
    _, after = projected_layers
    max_after = max(s for _, s in after)
    assert max_after <= 1.0001, f"max sigma_1 = {max_after:.6f}"


def test_constraint_holds_on_all_layers(projected_layers):
    _, after = projected_layers
    violations = sum(1 for _, s in after if not (s <= 1.0001))
    assert violations == 0, f"{violations} violations / {len(after)}"


# ---- Test 2: Information monotonicity through constrained operator ----

@pytest.fixture(scope="module")
def entropy_violations():
    """Count monotonicity violations H(G(X)) > H(X) over 16 constrained layers."""
    torch.manual_seed(0)
    g_viol = s_viol = 0
    n_layers = 16
    for i in range(n_layers):
        G = nn.Linear(64, 64, bias=False)
        with torch.no_grad():
            G.weight.mul_(2.5)
        project_to_unit_ball([("G", G)], target_max=1.0)
        x = torch.randn(512, 64) * (1.0 + 0.5 * i / n_layers)  # varied input scale
        with torch.no_grad():
            gx = G(x)
        _, h_in_g = gaussian_entropy(x)
        _, h_out_g = gaussian_entropy(gx)
        h_in_s, _, _ = spectral_entropy(x)
        h_out_s, _, _ = spectral_entropy(gx)
        if h_out_g > h_in_g + 0.01:
            g_viol += 1
        if h_out_s > h_in_s + 0.01:
            s_viol += 1
    return g_viol, s_viol, n_layers


def test_gaussian_entropy_has_no_monotonicity_violations(entropy_violations):
    g_viol, _, n_layers = entropy_violations
    assert g_viol == 0, f"{g_viol} / {n_layers} layers"


def test_spectral_entropy_has_no_monotonicity_violations(entropy_violations):
    _, s_viol, n_layers = entropy_violations
    assert s_viol == 0, f"{s_viol} / {n_layers} layers"


# ---- Test 3: Stochastic eigenvalue estimator returns sane values ----

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(16, 16)
        self.l2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.l2(torch.tanh(self.l1(x)))


def _loss_fn(model, x, y):
    return nn.functional.cross_entropy(model(x), y)


@pytest.fixture(scope="module")
def eigenvalue_estimates():
    torch.manual_seed(0)
    net = TinyNet()
    xb = torch.randn(32, 16)
    yb = torch.randint(0, 4, (32,))
    return [stochastic_eigenvalue(net, (xb, yb), _loss_fn) for _ in range(5)]


def test_eigenvalue_estimates_are_finite(eigenvalue_estimates):
    assert all(math.isfinite(v) for v in eigenvalue_estimates), (
        f"values = {[round(v, 3) for v in eigenvalue_estimates]}"
    )


def test_eigenvalue_estimates_are_bounded(eigenvalue_estimates):
    assert all(abs(v) < 1e4 for v in eigenvalue_estimates), (
        f"values = {[round(v, 3) for v in eigenvalue_estimates]}"
    )


# ---- Test 4: spectral_norm wrapper alternative (approximate enforcement) ----

def test_spectral_norm_converges_sigma1_toward_one():
    lin = nn.Linear(64, 64, bias=False)
    sn = nn.utils.spectral_norm(lin)
    x = torch.randn(128, 64)
    # Power iteration converges over repeated forward passes (by design;
    # a single pass gives a loose estimate). Run several, as in real training.
    for _ in range(20):
        _ = sn(x)
    sigma = torch.linalg.matrix_norm(sn.weight, ord=2).item()
    assert sigma <= 1.1, f"sigma_1 = {sigma:.4f} after 20 iters"