"""
metrics.py
==========
Validation metrics for PINN eigensolvers.

All metrics work on NumPy arrays and are independent of PyTorch.
In the notebooks, predicted eigenfunctions are evaluated on a dense
grid and passed here as NumPy arrays.

Metrics implemented
-------------------
  relative_frequency_error : primary frequency accuracy metric
  mac_score                : Modal Assurance Criterion (shape correlation)
  l2_mode_error            : normalised L2 error on mode shape
  orthogonality_residual   : off-diagonal mass-weighted inner product
  normalization_residual   : deviation from unit modal mass
  physical_consistency     : zero-crossing count check
"""

from __future__ import annotations
import numpy as np
from scipy.integrate import simpson


# ---------------------------------------------------------------------------
# 1.  Frequency error
# ---------------------------------------------------------------------------

def relative_frequency_error(
    omega_sq_pred: float | np.ndarray,
    omega_sq_ref: float | np.ndarray,
) -> float | np.ndarray:
    """
    Relative error in squared natural frequency (%).

    Parameters
    ----------
    omega_sq_pred : predicted omega^2
    omega_sq_ref  : reference omega^2 (analytical or FEM)

    Returns
    -------
    error : |pred - ref| / |ref| * 100  (%)
    """
    return np.abs(omega_sq_pred - omega_sq_ref) / np.abs(omega_sq_ref) * 100.0


# ---------------------------------------------------------------------------
# 2.  Modal Assurance Criterion
# ---------------------------------------------------------------------------

def mac_score(
    phi_pred: np.ndarray,
    phi_ref: np.ndarray,
    x: np.ndarray,
) -> float:
    """
    Modal Assurance Criterion between predicted and reference mode shapes.

    Uses Simpson's rule for integration over x in [0, 1].

    MAC = (∫ phi_pred * phi_ref dx)^2
          / (∫ phi_pred^2 dx * ∫ phi_ref^2 dx)

    Note: MAC is scale-invariant and sign-invariant.
    A value of 1.0 indicates identical shapes (up to scaling and sign).

    Parameters
    ----------
    phi_pred : (N,) predicted mode shape evaluated at x
    phi_ref  : (N,) reference mode shape evaluated at x
    x        : (N,) evaluation points in [0, 1]

    Returns
    -------
    mac : scalar in [0, 1]
    """
    cross = simpson(phi_pred * phi_ref, x=x)
    norm_p = simpson(phi_pred ** 2, x=x)
    norm_r = simpson(phi_ref  ** 2, x=x)

    denom = norm_p * norm_r
    if denom < 1e-30:
        return 0.0

    return float(cross ** 2 / denom)


# ---------------------------------------------------------------------------
# 3.  L2 mode shape error
# ---------------------------------------------------------------------------

def l2_mode_error(
    phi_pred: np.ndarray,
    phi_ref: np.ndarray,
    x: np.ndarray,
    m_vals: np.ndarray | None = None,
) -> float:
    """
    Normalised L2 error on the mode shape (%).

    Aligns sign of phi_pred with phi_ref before computing error.
    If m_vals provided, uses mass-weighted L2 norm.

    Parameters
    ----------
    phi_pred : (N,) predicted mode shape
    phi_ref  : (N,) reference mode shape (should be mass-normalised)
    x        : (N,) evaluation points
    m_vals   : (N,) mass density values, or None for unweighted

    Returns
    -------
    error : ||phi_pred - phi_ref|| / ||phi_ref|| * 100  (%)
    """
    # Align sign
    if np.sum(phi_pred * phi_ref) < 0:
        phi_pred = -phi_pred

    # Normalise phi_pred to match phi_ref's L2 norm
    if m_vals is not None:
        norm_pred = np.sqrt(simpson(m_vals * phi_pred ** 2, x=x))
        norm_ref  = np.sqrt(simpson(m_vals * phi_ref  ** 2, x=x))
    else:
        norm_pred = np.sqrt(simpson(phi_pred ** 2, x=x))
        norm_ref  = np.sqrt(simpson(phi_ref  ** 2, x=x))

    if norm_pred < 1e-15:
        return 100.0

    phi_pred_norm = phi_pred * (norm_ref / norm_pred)

    diff_sq = (phi_pred_norm - phi_ref) ** 2
    if m_vals is not None:
        err = np.sqrt(simpson(m_vals * diff_sq, x=x)) / norm_ref
    else:
        err = np.sqrt(simpson(diff_sq, x=x)) / norm_ref

    return float(err * 100.0)


# ---------------------------------------------------------------------------
# 4.  Orthogonality residual
# ---------------------------------------------------------------------------

def orthogonality_residual(
    phi_modes: np.ndarray,
    x: np.ndarray,
    m_vals: np.ndarray,
) -> np.ndarray:
    """
    Compute the off-diagonal elements of the mass-weighted Gram matrix.

    G_nk = ∫ m(x) phi_n(x) phi_k(x) dx

    For a correctly orthogonal set: G = I (identity).
    Returns the matrix of all inner products.

    Parameters
    ----------
    phi_modes : (N, n_modes) mode shapes evaluated at x, mass-normalised
    x         : (N,) evaluation grid
    m_vals    : (N,) mass density at evaluation points

    Returns
    -------
    G : (n_modes, n_modes) Gram matrix
    """
    n_modes = phi_modes.shape[1]
    G = np.zeros((n_modes, n_modes))

    for i in range(n_modes):
        for j in range(n_modes):
            G[i, j] = simpson(m_vals * phi_modes[:, i] * phi_modes[:, j], x=x)

    return G


# ---------------------------------------------------------------------------
# 5.  Normalization residual
# ---------------------------------------------------------------------------

def normalization_residual(
    phi: np.ndarray,
    x: np.ndarray,
    m_vals: np.ndarray,
) -> float:
    """
    |∫ m(x) phi^2 dx - 1| — deviation from unit modal mass.

    Parameters
    ----------
    phi    : (N,) mode shape values
    x      : (N,) evaluation points
    m_vals : (N,) mass density values

    Returns
    -------
    residual : scalar, should be < 0.01 for a well-normalised mode
    """
    modal_mass = simpson(m_vals * phi ** 2, x=x)
    return float(abs(modal_mass - 1.0))


# ---------------------------------------------------------------------------
# 6.  Physical consistency: zero-crossing count
# ---------------------------------------------------------------------------

def count_interior_nodes(phi: np.ndarray, x: np.ndarray) -> int:
    """
    Count the number of interior zero crossings of a mode shape.

    The n-th mode should have exactly n-1 interior nodes.
    Detects sign changes in the interior of the domain (excluding endpoints).

    Parameters
    ----------
    phi : (N,) mode shape values
    x   : (N,) evaluation grid (endpoints at x[0]=0, x[-1]=1)

    Returns
    -------
    n_nodes : integer count of interior zero crossings
    """
    # Use interior points only
    phi_interior = phi[1:-1]
    sign_changes = np.sum(np.diff(np.sign(phi_interior)) != 0)
    return int(sign_changes)


# ---------------------------------------------------------------------------
# 7.  Full per-mode validation report
# ---------------------------------------------------------------------------

def validate_mode(
    mode_idx: int,           # 0-based
    omega_sq_pred: float,
    phi_pred: np.ndarray,
    omega_sq_ref: float,
    phi_ref: np.ndarray,
    x: np.ndarray,
    m_vals: np.ndarray,
) -> dict:
    """
    Compute all validation metrics for a single predicted mode.

    Returns
    -------
    report : dict with keys:
        mode          : 1-based mode number
        freq_error_pct: relative omega^2 error (%)
        mac           : Modal Assurance Criterion
        l2_error_pct  : L2 mode shape error (%)
        norm_residual : |∫m phi^2 - 1|
        n_nodes_pred  : interior zero crossings in prediction
        n_nodes_exp   : expected interior zero crossings (= mode_idx)
        nodes_correct : bool
        meets_minimum : bool (all metrics pass minimum tier)
        meets_publish : bool (all metrics pass publication tier)
    """
    freq_err = relative_frequency_error(omega_sq_pred, omega_sq_ref)
    mac      = mac_score(phi_pred, phi_ref, x)
    l2_err   = l2_mode_error(phi_pred, phi_ref, x, m_vals)
    norm_res = normalization_residual(phi_pred, x, m_vals)
    n_nodes  = count_interior_nodes(phi_pred, x)
    n_exp    = mode_idx  # mode n has n-1 interior nodes (0-based: mode_idx nodes)

    meets_min = (
        freq_err   < 1.0   and
        mac        > 0.99  and
        l2_err     < 2.0   and
        norm_res   < 0.01  and
        n_nodes    == n_exp
    )
    meets_pub = (
        freq_err   < 0.5   and
        mac        > 0.999 and
        l2_err     < 0.5   and
        norm_res   < 0.01  and
        n_nodes    == n_exp
    )

    return {
        "mode":           mode_idx + 1,
        "omega_sq_pred":  omega_sq_pred,
        "omega_sq_ref":   omega_sq_ref,
        "freq_error_pct": float(freq_err),
        "mac":            float(mac),
        "l2_error_pct":   float(l2_err),
        "norm_residual":  float(norm_res),
        "n_nodes_pred":   n_nodes,
        "n_nodes_exp":    n_exp,
        "nodes_correct":  n_nodes == n_exp,
        "meets_minimum":  meets_min,
        "meets_publish":  meets_pub,
    }


# ---------------------------------------------------------------------------
# Aliases and constants expected by notebooks and tests
# ---------------------------------------------------------------------------

THRESHOLDS = {
    "freq_error_acceptable":  1.0,
    "freq_error_publication": 0.5,
    "mac_acceptable":         0.990,
    "mac_publication":        0.999,
    "l2_acceptable":          2.0,
    "l2_publication":         0.5,
    "orth_residual":          0.05,
}


def zero_crossing_count(phi: np.ndarray) -> int:
    """Count interior sign changes in a mode shape array (alias for count_interior_nodes)."""
    signs = np.sign(phi)
    signs = signs[signs != 0]
    if len(signs) < 2:
        return 0
    return int(np.sum(np.diff(signs) != 0))


def check_mode_acceptance(
    mode_n: int,
    omega2_pred: float,
    omega2_ref: float,
    phi_pred: np.ndarray,
    phi_ref: np.ndarray,
    x: np.ndarray,
    label: str = "",
) -> dict:
    """
    Run all publication-tier acceptance criteria for one mode.
    Returns a dict with metric values and pass/fail flags.
    """
    T        = THRESHOLDS
    freq_err = relative_frequency_error(omega2_pred, omega2_ref)
    mac      = mac_score(phi_pred, phi_ref, x)
    l2_err   = l2_mode_error(phi_pred, phi_ref, x)
    n_zeros  = zero_crossing_count(phi_pred)

    result = {
        "mode":              mode_n,
        "label":             label,
        "omega2_pred":       omega2_pred,
        "omega2_ref":        omega2_ref,
        "freq_error_pct":    freq_err,
        "mac":               mac,
        "l2_error_pct":      l2_err,
        "n_zero_crossings":  n_zeros,
        "expected_zeros":    mode_n - 1,
        "zeros_correct":     int(n_zeros == mode_n - 1),
        "freq_pass_pub":     int(freq_err  < T["freq_error_publication"]),
        "mac_pass_pub":      int(mac       > T["mac_publication"]),
        "l2_pass_pub":       int(l2_err    < T["l2_publication"]),
    }
    result["pass_all_pub"] = int(
        result["freq_pass_pub"] and result["mac_pass_pub"] and
        result["l2_pass_pub"]   and result["zeros_correct"]
    )
    status = "PASS" if result["pass_all_pub"] else "FAIL"
    print(f"  [{status}] Mode {mode_n} {label}: "
          f"ω²_err={freq_err:.4f}%  MAC={mac:.6f}  "
          f"L2={l2_err:.4f}%  zeros={n_zeros}/{mode_n-1}")
    return result
