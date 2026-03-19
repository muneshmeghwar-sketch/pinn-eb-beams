"""
beam_physics.py
===============
Beam property functions, BC ansatz constructors, and analytical reference
values for the Euler-Bernoulli eigenvalue problem.

All torch functions are autodiff-compatible.
All numpy functions are used for FEM reference and validation only.
"""

from __future__ import annotations
import numpy as np
from typing import Callable


# ---------------------------------------------------------------------------
# Beam profile callables  (torch-compatible, also work with numpy arrays)
# ---------------------------------------------------------------------------

class BeamProfile:
    """Container for EI(x) and m(x) functions with string label."""
    def __init__(self, name: str, EI_fn: Callable, m_fn: Callable):
        self.name = name
        self.EI = EI_fn
        self.m  = m_fn

    def __repr__(self) -> str:
        return f"BeamProfile('{self.name}')"


def _EI_uniform(x):  return x * 0.0 + 1.0
def _m_uniform(x):   return x * 0.0 + 1.0
def _EI_tapered(x):  return (1.0 - 0.4 * x) ** 4
def _m_tapered(x):   return (1.0 - 0.4 * x) ** 2


BEAM_PROFILES: dict[str, BeamProfile] = {
    "uniform": BeamProfile("uniform", _EI_uniform, _m_uniform),
    "tapered": BeamProfile("tapered", _EI_tapered, _m_tapered),
}


# ---------------------------------------------------------------------------
# BC ansatz (torch-compatible)
# ---------------------------------------------------------------------------

def ansatz_SS(x):
    """Lambda(x) = x*(1-x).  Enforces phi(0)=phi(1)=0."""
    return x * (1.0 - x)


def ansatz_CF(x):
    """Lambda(x) = x^2.  Enforces phi(0)=0, phi'(0)=0."""
    return x ** 2


ANSATZ: dict[str, Callable] = {
    "SS": ansatz_SS,
    "CF": ansatz_CF,
}


# ---------------------------------------------------------------------------
# Analytical reference values (numpy, exact)
# ---------------------------------------------------------------------------

def analytical_uniform_SS(n_modes: int = 6) -> np.ndarray:
    """
    Exact omega_n^2 = (n*pi)^4 for uniform simply-supported beam.
    Returns array of length n_modes, ascending order.
    """
    return (np.arange(1, n_modes + 1) * np.pi) ** 4


def analytical_uniform_CF(n_modes: int = 6) -> np.ndarray:
    """
    Exact omega_n^2 = beta_n^4 for uniform clamped-free beam.
    Roots of: cos(beta)*cosh(beta) + 1 = 0, found via brentq.
    Returns array of length n_modes, ascending order.
    """
    from scipy.optimize import brentq

    def char_eq(b: float) -> float:
        return np.cos(b) * np.cosh(b) + 1.0

    # Known approximate roots: (2n-1)*pi/2 with small correction
    centers = np.array([1.8751, 4.6941, 7.8548, 10.9956, 14.1372, 17.2788])
    betas = np.zeros(n_modes)
    for i in range(n_modes):
        lo, hi = centers[i] - 0.45, centers[i] + 0.45
        betas[i] = brentq(char_eq, lo, hi, xtol=1e-14, rtol=1e-14)
    return betas ** 4


def mode_shape_uniform_SS_np(x: np.ndarray, n: int) -> np.ndarray:
    """
    Mass-normalized mode shape: phi_n(x) = sqrt(2)*sin(n*pi*x).
    Integral of m*phi^2 over [0,1] = 1 for m=1.
    """
    return np.sqrt(2.0) * np.sin(n * np.pi * x)


# ---------------------------------------------------------------------------
# Physical consistency predicates
# ---------------------------------------------------------------------------

def check_frequency_ordering(freqs: np.ndarray, label: str = "") -> bool:
    """Assert omega_1^2 < omega_2^2 < ... (strict monotone)."""
    ok = bool(np.all(np.diff(freqs) > 0))
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] Frequency ordering check {label}: {np.round(freqs, 2)}")
    return ok


def check_tapered_below_uniform(
    freqs_tapered: np.ndarray, freqs_uniform: np.ndarray, label: str = ""
) -> bool:
    """
    Physical consistency: tapered beam has lower stiffness -> lower frequencies.
    Assert omega_n^2(tapered) < omega_n^2(uniform) for all n.
    """
    ok = bool(np.all(freqs_tapered < freqs_uniform))
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] Tapered < Uniform check {label}")
    if not ok:
        violations = np.where(freqs_tapered >= freqs_uniform)[0] + 1
        print(f"       Violations at modes: {violations}")
    return ok
