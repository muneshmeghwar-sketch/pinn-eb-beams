"""
pinn_model.py
=============
Complete PINN eigensolver implementing the Rayleigh Quotient + Gram-Schmidt
(RQ-GS) framework for Euler-Bernoulli beam eigenvalue problems.

Architecture:
  x → FourierEmbedding(B) → MLP(5x64, tanh) → scalar N(x;θ)
  φ̃(x;θ) = Λ(x) · N(x;θ)       [hard BC enforcement]
  φ̂(x;θ) = GS_project(φ̃)       [orthogonalize against prior modes]
  φ(x;θ)  = φ̂ / ∥φ̂∥_m           [mass-normalize]
  L(θ)    = ∫ EI(x)[φ''(x;θ)]² dx  [Rayleigh quotient, 2nd-order autodiff only]

All integrals approximated via Gauss-Legendre quadrature (200 points).
Collocation for auxiliary checks uses 300 Chebyshev nodes.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import numpy as np
from typing import Callable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Quadrature utilities
# ---------------------------------------------------------------------------

def gauss_legendre_nodes_weights(
    n: int, device: torch.device, dtype: torch.dtype = torch.float64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gauss-Legendre nodes and weights on [0, 1].

    Returns
    -------
    nodes   : (n, 1) tensor
    weights : (n, 1) tensor
    """
    nodes_np, weights_np = np.polynomial.legendre.leggauss(n)
    # Map from [-1,1] to [0,1]
    nodes_np   = 0.5 * (nodes_np + 1.0)
    weights_np = 0.5 * weights_np
    nodes   = torch.tensor(nodes_np,   dtype=dtype, device=device).unsqueeze(1)
    weights = torch.tensor(weights_np, dtype=dtype, device=device).unsqueeze(1)
    return nodes, weights


def chebyshev_nodes(
    n: int, device: torch.device, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """
    Chebyshev nodes on (0, 1), excluding endpoints.
    Concentrates resolution near boundaries for 4th-order derivatives.
    """
    k = torch.arange(1, n + 1, dtype=dtype, device=device)
    nodes = 0.5 * (1.0 - torch.cos(np.pi * k / (n + 1)))
    return nodes.unsqueeze(1)


# ---------------------------------------------------------------------------
# Fourier Feature Embedding
# ---------------------------------------------------------------------------

class FourierEmbedding(nn.Module):
    """
    Deterministic Fourier feature embedding.

    Frequencies: b_i = i*pi for i = 1, ..., B
    Output: [cos(b_1*x), sin(b_1*x), ..., cos(b_B*x), sin(b_B*x)] ∈ R^{2B}

    Rationale: b_i = i*pi are exactly the wavenumbers of SS beam modes.
    This is strictly superior to random Fourier features for this problem.
    """

    def __init__(self, B: int):
        super().__init__()
        freqs = torch.arange(1, B + 1, dtype=torch.float64) * np.pi
        self.register_buffer("freqs", freqs)
        self.output_dim = 2 * B

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1)  →  out: (N, 2B)
        z = x * self.freqs  # (N, B) via broadcast
        return torch.cat([torch.cos(z), torch.sin(z)], dim=-1)


# ---------------------------------------------------------------------------
# MLP Backbone
# ---------------------------------------------------------------------------

class BeamMLP(nn.Module):
    """
    5-hidden-layer MLP with tanh activations.
    Input: Fourier features (2B,) → Output: scalar.

    Xavier initialization ensures gradient flow at start of training.
    """

    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = input_dim
        for _ in range(5):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.Tanh())
            in_dim = hidden
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)  # (N, 1)


# ---------------------------------------------------------------------------
# Full PINN Eigensolver (one mode at a time)
# ---------------------------------------------------------------------------

class PINNEigensolver(nn.Module):
    """
    Complete RQ-GS PINN for a single eigenmode.

    Parameters
    ----------
    bc_type      : 'SS' or 'CF'
    EI_fn        : callable EI(x) -> tensor
    m_fn         : callable m(x) -> tensor
    B            : Fourier embedding bandwidth
    hidden       : MLP hidden layer width
    n_quad       : number of GL quadrature points for integrals
    prior_modes  : list of (nodes, values) for frozen eigenfunctions from
                   previous modes. Each entry is a tuple:
                   (x_quad: Tensor, phi_vals: Tensor) — stored at quad nodes.
    """

    def __init__(
        self,
        bc_type: str,
        EI_fn: Callable,
        m_fn: Callable,
        B: int = 6,
        hidden: int = 64,
        n_quad: int = 200,
        prior_modes: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ):
        super().__init__()
        assert bc_type in ("SS", "CF"), f"Unknown BC type: {bc_type}"

        self.bc_type    = bc_type
        self.EI_fn      = EI_fn
        self.m_fn       = m_fn
        self.B          = B
        self.n_quad     = n_quad
        self.prior_modes = prior_modes or []

        # Network
        self.embed = FourierEmbedding(B)
        self.mlp   = BeamMLP(input_dim=2 * B, hidden=hidden)

        # BC ansatz
        if bc_type == "SS":
            self._ansatz = lambda x: x * (1.0 - x)
        else:  # CF
            self._ansatz = lambda x: x ** 2

    # ------------------------------------------------------------------
    # Raw network output with hard BCs
    # ------------------------------------------------------------------

    def phi_raw(self, x: torch.Tensor) -> torch.Tensor:
        """φ̃(x;θ) = Λ(x) · N(x;θ).  Hard BCs satisfied."""
        feat  = self.embed(x)
        N_out = self.mlp(feat)          # (N, 1)
        lam   = self._ansatz(x)         # (N, 1)
        return lam * N_out

    # ------------------------------------------------------------------
    # Gram-Schmidt projection and mass normalization
    # ------------------------------------------------------------------

    def phi_orthonormal(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute mass-orthonormal eigenfunction via Gram-Schmidt.

        Parameters
        ----------
        x       : (N, 1) quadrature nodes, requires_grad=True
        weights : (N, 1) quadrature weights

        Returns
        -------
        phi_n : (N, 1) — mass-orthonormal to all prior modes
        """
        m_vals = self.m_fn(x)              # (N, 1)
        phi    = self.phi_raw(x)           # (N, 1)

        # Project out all prior modes (double precision for inner products)
        for (_, phi_k) in self.prior_modes:
            # phi_k is stored at the same quadrature nodes
            # c_k = integral m * phi_tilde * phi_k dx
            c_k = (weights * m_vals * phi * phi_k).sum()
            phi = phi - c_k * phi_k

        # Two-pass Gram-Schmidt for numerical stability
        for (_, phi_k) in self.prior_modes:
            c_k = (weights * m_vals * phi * phi_k).sum()
            phi = phi - c_k * phi_k

        # Mass-normalize: Z = sqrt(integral m * phi^2 dx)
        Z   = ((weights * m_vals * phi ** 2).sum()).sqrt()
        phi = phi / (Z + 1e-30)  # guard against zero-norm during early training

        return phi

    # ------------------------------------------------------------------
    # Second derivative for Rayleigh quotient
    # ------------------------------------------------------------------

    def phi_second_deriv(
        self, x: torch.Tensor, weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute phi_n(x) and phi_n''(x) at quadrature nodes.
        Uses 2nd-order autodiff only (not 4th-order).

        Returns
        -------
        phi  : (N, 1) orthonormal eigenfunction values
        dphi2: (N, 1) second derivative values
        """
        phi = self.phi_orthonormal(x, weights)

        # First derivative via autograd
        dphi1 = torch.autograd.grad(
            phi, x,
            grad_outputs=torch.ones_like(phi),
            create_graph=True,
            retain_graph=True,
        )[0]  # (N, 1)

        # Second derivative via autograd
        dphi2 = torch.autograd.grad(
            dphi1, x,
            grad_outputs=torch.ones_like(dphi1),
            create_graph=True,
            retain_graph=True,
        )[0]  # (N, 1)

        return phi, dphi2

    # ------------------------------------------------------------------
    # Rayleigh quotient loss
    # ------------------------------------------------------------------

    def rayleigh_quotient(
        self, x: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """
        L(θ) = ∫₀¹ EI(x) [φ''(x;θ)]² dx

        After Gram-Schmidt + normalization, denominator = 1.
        L(θ) = ω_n² at the minimizer.

        Uses only 2nd-order autodiff (not 4th-order).
        """
        _, dphi2 = self.phi_second_deriv(x, weights)
        EI_vals  = self.EI_fn(x)            # (N, 1)
        rq       = (weights * EI_vals * dphi2 ** 2).sum()
        return rq

    # ------------------------------------------------------------------
    # Eigenvalue readout
    # ------------------------------------------------------------------

    @torch.no_grad()
    def compute_eigenvalue(
        self, x: torch.Tensor, weights: torch.Tensor
    ) -> float:
        """Read off ω_n² as the converged Rayleigh quotient value."""
        x_rg = x.requires_grad_(True)
        rq   = self.rayleigh_quotient(x_rg, weights)
        return float(rq.item())

    @torch.no_grad()
    def get_mode_shape(
        self, x: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Return normalized mode shape values at given x (no grad required for x)."""
        x_rg = x.clone().requires_grad_(True)
        phi  = self.phi_orthonormal(x_rg, weights)
        return phi.detach()

    # ------------------------------------------------------------------
    # Forward: returns loss (Rayleigh quotient)
    # ------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Training forward pass: returns Rayleigh quotient scalar."""
        return self.rayleigh_quotient(x, weights)


# ---------------------------------------------------------------------------
# Frequency transfer initialization
# ---------------------------------------------------------------------------

def frequency_transfer_init(
    model: PINNEigensolver,
    prev_model: PINNEigensolver,
    noise_scale: float = 0.01,
    seed: Optional[int] = None,
) -> None:
    """
    Initialize model weights from prev_model with small isotropic noise.

    θ_n^(0) = θ*_{n-1} + ε * z,   z ~ N(0, I),
    ε = noise_scale * ‖θ*_{n-1}‖

    Breaks symmetry with the previous minimum while preserving
    the learned frequency content.
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Copy weights
    model.load_state_dict(prev_model.state_dict())

    # Compute noise scale
    param_norm = sum(p.norm().item() ** 2 for p in prev_model.parameters()) ** 0.5
    eps = noise_scale * param_norm

    # Add noise
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * eps)

    print(f"  Frequency transfer: ‖θ‖ = {param_norm:.4f},  ε = {eps:.6f}")
