"""
trainer.py
==========
Two-stage training engine: Adam → L-BFGS.

Implements:
  - Cosine LR decay for Adam
  - L-BFGS with strong Wolfe line search
  - Convergence monitoring (Rayleigh quotient plateau detection)
  - Per-iteration logging at configurable intervals
  - Early stopping when eigenvalue change < tol for patience steps
"""

from __future__ import annotations
import torch
import torch.optim as optim
import numpy as np
import time
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Training configuration dataclass
# ---------------------------------------------------------------------------

class TrainConfig:
    """All hyperparameters for a single mode training run."""

    def __init__(
        self,
        # Adam phase
        adam_steps:    int   = 10_000,
        adam_lr:       float = 1e-3,
        adam_lr_final: float = 1e-5,   # cosine decay target
        # L-BFGS phase
        lbfgs_steps:   int   = 3_000,
        lbfgs_lr:      float = 0.1,
        lbfgs_history: int   = 50,
        # Convergence
        patience:      int   = 500,    # steps without improvement
        tol_rq:        float = 1e-6,   # relative RQ change for convergence
        # Logging
        log_every:     int   = 500,
        # Quadrature
        n_quad:        int   = 200,
    ):
        self.adam_steps    = adam_steps
        self.adam_lr       = adam_lr
        self.adam_lr_final = adam_lr_final
        self.lbfgs_steps   = lbfgs_steps
        self.lbfgs_lr      = lbfgs_lr
        self.lbfgs_history = lbfgs_history
        self.patience      = patience
        self.tol_rq        = tol_rq
        self.log_every     = log_every
        self.n_quad        = n_quad


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_mode(
    model,                           # PINNEigensolver
    config: TrainConfig,
    device: torch.device,
    dtype:  torch.dtype = torch.float64,
    ref_omega2: Optional[float] = None,  # for logging relative error
    mode_label: str = "",
) -> dict:
    """
    Train a single PINNEigensolver to convergence.

    Returns
    -------
    history : dict with keys:
        'rq_history'     : list of Rayleigh quotient values per log step
        'adam_steps'     : actual Adam steps taken
        'lbfgs_iters'    : actual L-BFGS iterations taken
        'omega2_final'   : final eigenvalue estimate
        'converged'      : bool
        'train_time_sec' : float
    """
    from pinn_model import gauss_legendre_nodes_weights

    # Fixed quadrature nodes (not re-sampled during training)
    x_quad, w_quad = gauss_legendre_nodes_weights(config.n_quad, device, dtype)
    x_quad = x_quad.requires_grad_(True)

    model = model.to(device).to(dtype)

    rq_history  = []
    t_start     = time.time()
    best_rq     = float("inf")
    patience_ct = 0

    # ------------------------------------------------------------------
    # Phase 1: Adam with cosine LR decay
    # ------------------------------------------------------------------
    print(f"\n  [{mode_label}] Adam phase: {config.adam_steps} steps")
    optimizer_adam = optim.Adam(model.parameters(), lr=config.adam_lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_adam,
        T_max=config.adam_steps,
        eta_min=config.adam_lr_final,
    )

    adam_taken = 0
    for step in range(config.adam_steps):
        optimizer_adam.zero_grad()
        rq = model(x_quad, w_quad)
        rq.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer_adam.step()
        scheduler.step()

        rq_val = float(rq.item())

        # Convergence check
        if rq_val < best_rq:
            rel_improvement = (best_rq - rq_val) / (abs(best_rq) + 1e-30)
            if rel_improvement < config.tol_rq:
                patience_ct += 1
            else:
                patience_ct = 0
            best_rq = rq_val
        else:
            patience_ct += 1

        # Logging
        if step % config.log_every == 0 or step == config.adam_steps - 1:
            lr_now = scheduler.get_last_lr()[0]
            msg = (f"    Adam {step:6d}: RQ = {rq_val:14.6f}  "
                   f"lr = {lr_now:.2e}")
            if ref_omega2 is not None:
                err_pct = abs(rq_val - ref_omega2) / ref_omega2 * 100
                msg += f"  err = {err_pct:.4f}%"
            print(msg)
            rq_history.append(rq_val)

        adam_taken = step + 1
        if patience_ct >= config.patience:
            print(f"    Adam early stop at step {step} (patience={config.patience})")
            break

    # ------------------------------------------------------------------
    # Phase 2: L-BFGS
    # ------------------------------------------------------------------
    print(f"  [{mode_label}] L-BFGS phase: up to {config.lbfgs_steps} iters")
    optimizer_lbfgs = optim.LBFGS(
        model.parameters(),
        lr=config.lbfgs_lr,
        max_iter=20,
        history_size=config.lbfgs_history,
        line_search_fn="strong_wolfe",
    )

    lbfgs_iters  = 0
    best_rq_lbfgs = float("inf")
    patience_ct   = 0

    for outer_step in range(config.lbfgs_steps // 20):
        def closure():
            optimizer_lbfgs.zero_grad()
            rq = model(x_quad, w_quad)
            rq.backward()
            return rq

        rq_before = float(model(x_quad, w_quad).item())
        optimizer_lbfgs.step(closure)
        rq_after  = float(model(x_quad, w_quad).item())
        lbfgs_iters += 20

        rq_history.append(rq_after)

        # Convergence
        if rq_after < best_rq_lbfgs:
            rel_imp = (best_rq_lbfgs - rq_after) / (abs(best_rq_lbfgs) + 1e-30)
            patience_ct = 0 if rel_imp > config.tol_rq * 0.1 else patience_ct + 1
            best_rq_lbfgs = rq_after
        else:
            patience_ct += 1

        if (outer_step + 1) % (config.log_every // 20) == 0:
            msg = (f"    LBFGS {lbfgs_iters:5d}: RQ = {rq_after:14.6f}")
            if ref_omega2 is not None:
                err_pct = abs(rq_after - ref_omega2) / ref_omega2 * 100
                msg += f"  err = {err_pct:.4f}%"
            print(msg)

        if patience_ct >= (config.patience // 20):
            print(f"    L-BFGS early stop at iter {lbfgs_iters}")
            break

    # ------------------------------------------------------------------
    # Final readout
    # ------------------------------------------------------------------
    omega2_final = float(model(x_quad, w_quad).item())
    converged    = (ref_omega2 is None) or (
        abs(omega2_final - ref_omega2) / ref_omega2 * 100 < 1.0
    )
    elapsed = time.time() - t_start

    print(f"\n  [{mode_label}] DONE — ω² = {omega2_final:.6f}  "
          f"({'CONVERGED' if converged else 'NOT CONVERGED'})  "
          f"time = {elapsed:.1f}s")
    if ref_omega2 is not None:
        final_err = abs(omega2_final - ref_omega2) / ref_omega2 * 100
        print(f"  [{mode_label}] Final error = {final_err:.6f}%  "
              f"(ref = {ref_omega2:.6f})")

    return {
        "rq_history":      rq_history,
        "adam_steps":      adam_taken,
        "lbfgs_iters":     lbfgs_iters,
        "omega2_final":    omega2_final,
        "converged":       converged,
        "train_time_sec":  elapsed,
    }
