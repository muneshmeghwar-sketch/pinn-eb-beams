"""
test_components.py
==================
Unit tests for all core modules.
Run with:  python tests/test_components.py
Or:        pytest tests/test_components.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

PASS, FAIL = 0, 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        print(f"  [PASS] {name}")
        PASS += 1
    else:
        print(f"  [FAIL] {name}  {detail}")
        FAIL += 1


# ─────────────────────────────────────────────────────────────────────────────
def test_analytical_references():
    """Analytical reference values are self-consistent."""
    print("\n1. Analytical references")
    from beam_physics import analytical_uniform_SS, analytical_uniform_CF

    # SS: exact formula
    freqs = analytical_uniform_SS(6)
    exact = (np.arange(1, 7) * np.pi) ** 4
    check("SS values match (n*pi)^4", np.allclose(freqs, exact, rtol=1e-12))
    check("SS monotone ascending",    np.all(np.diff(freqs) > 0))

    # CF: roots of cos(b)*cosh(b)+1=0
    freqs_cf = analytical_uniform_CF(6)
    betas    = freqs_cf ** 0.25
    resid    = np.abs(np.cos(betas) * np.cosh(betas) + 1.0) / np.cosh(betas)
    check("CF characteristic residual < 1e-12", resid.max() < 1e-12,
          f"max={resid.max():.2e}")
    check("CF monotone ascending", np.all(np.diff(freqs_cf) > 0))


# ─────────────────────────────────────────────────────────────────────────────
def test_beam_profiles():
    """Beam profile functions are positive and evaluate correctly."""
    print("\n2. Beam profiles")
    from beam_physics import BEAM_PROFILES

    x = np.linspace(0, 1, 101)
    for name, profile in BEAM_PROFILES.items():
        EI_vals = profile.EI(x)
        m_vals  = profile.m(x)
        check(f"{name}: EI > 0 everywhere", np.all(EI_vals > 0))
        check(f"{name}: m  > 0 everywhere", np.all(m_vals  > 0))

    # Spot-check tapered
    p = BEAM_PROFILES["tapered"]
    check("tapered EI(0.5) == (0.8)^4", np.isclose(p.EI(0.5), 0.8**4, rtol=1e-12))
    check("tapered m(0.5)  == (0.8)^2", np.isclose(p.m(0.5),  0.8**2, rtol=1e-12))


# ─────────────────────────────────────────────────────────────────────────────
def test_bc_ansatz():
    """BC ansatz functions satisfy essential boundary conditions."""
    print("\n3. BC ansatz")
    from beam_physics import ANSATZ

    eps = 1e-15
    lam_SS = ANSATZ["SS"]
    check("SS ansatz: phi(0)=0", abs(lam_SS(0.0)) < eps)
    check("SS ansatz: phi(1)=0", abs(lam_SS(1.0)) < eps)

    lam_CF = ANSATZ["CF"]
    h = 1e-7
    dphi0 = (lam_CF(h) - lam_CF(0.0)) / h
    check("CF ansatz: phi(0)=0",   abs(lam_CF(0.0)) < eps)
    check("CF ansatz: phi'(0)≈0",  abs(dphi0) < 1e-6, f"dphi'(0)={dphi0:.2e}")


# ─────────────────────────────────────────────────────────────────────────────
def test_rayleigh_quotient_SS():
    """Rayleigh quotient returns pi^4 for exact SS mode 1."""
    print("\n4. Rayleigh quotient — Uniform SS mode 1")
    phi    = lambda x: np.sqrt(2) * np.sin(np.pi * x)
    phi_pp = lambda x: -np.sqrt(2) * np.pi**2 * np.sin(np.pi * x)
    num, _ = quad(lambda x: phi_pp(x)**2, 0, 1)
    den, _ = quad(lambda x: phi(x)**2,    0, 1)
    RQ     = num / den
    exact  = np.pi**4
    check("RQ[phi_1^SS] == pi^4", abs(RQ - exact) / exact < 1e-10,
          f"RQ={RQ:.8f}, pi^4={exact:.8f}")


# ─────────────────────────────────────────────────────────────────────────────
def test_rayleigh_quotient_CF():
    """Rayleigh quotient returns beta_1^4 for exact CF mode 1."""
    print("\n5. Rayleigh quotient — Uniform CF mode 1")
    from beam_physics import analytical_uniform_CF
    beta1 = analytical_uniform_CF(1)[0] ** 0.25
    b     = beta1
    sig   = (np.cosh(b) + np.cos(b)) / (np.sinh(b) + np.sin(b))
    phi    = lambda x: np.cosh(b*x)-np.cos(b*x) - sig*(np.sinh(b*x)-np.sin(b*x))
    phi_pp = lambda x: b**2*(np.cosh(b*x)+np.cos(b*x)) - sig*b**2*(np.sinh(b*x)+np.sin(b*x))
    num, _ = quad(lambda x: phi_pp(x)**2, 0, 1)
    den, _ = quad(lambda x: phi(x)**2,    0, 1)
    RQ     = num / den
    exact  = b**4
    check("RQ[phi_1^CF] == beta_1^4", abs(RQ - exact) / exact < 1e-8,
          f"RQ={RQ:.8f}, beta^4={exact:.8f}")


# ─────────────────────────────────────────────────────────────────────────────
def test_gram_schmidt():
    """Gram-Schmidt projection produces exact orthogonality."""
    print("\n6. Gram-Schmidt orthogonality")
    phi1 = lambda x: np.sqrt(2) * np.sin(np.pi * x)
    psi  = lambda x: x * (1 - x)
    c, _ = quad(lambda x: phi1(x) * psi(x), 0, 1)
    proj = lambda x: psi(x) - c * phi1(x)
    inner, _ = quad(lambda x: phi1(x) * proj(x), 0, 1)
    check("GS inner product < 1e-12", abs(inner) < 1e-12,
          f"inner={inner:.2e}")

    # Two-pass stability
    c2, _ = quad(lambda x: phi1(x) * proj(x), 0, 1)
    proj2 = lambda x: proj(x) - c2 * phi1(x)
    inner2, _ = quad(lambda x: phi1(x) * proj2(x), 0, 1)
    check("Two-pass GS inner product < 1e-14", abs(inner2) < 1e-14,
          f"inner2={inner2:.2e}")


# ─────────────────────────────────────────────────────────────────────────────
def test_fem_references():
    """FEM reference file loads and passes physical consistency checks."""
    print("\n7. FEM reference file")
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'fem_references.npz')
    if not os.path.exists(data_path):
        print("  [SKIP] data/fem_references.npz not found — run scripts/validate_fem.py first")
        return

    refs = np.load(data_path)
    for cfg in ['uniform_SS', 'uniform_CF', 'tapered_SS', 'tapered_CF']:
        vals = refs[f'{cfg}_omega2']
        check(f"{cfg}: 6 values",        len(vals) == 6)
        check(f"{cfg}: all positive",    np.all(vals > 0))
        check(f"{cfg}: monotone",        np.all(np.diff(vals) > 0))

    from beam_physics import analytical_uniform_SS, analytical_uniform_CF
    anal_SS = analytical_uniform_SS(6)
    anal_CF = analytical_uniform_CF(6)
    err_SS  = np.abs(refs['uniform_SS_omega2'] - anal_SS) / anal_SS * 100
    err_CF  = np.abs(refs['uniform_CF_omega2'] - anal_CF) / anal_CF * 100
    check("FEM uniform SS: max error < 0.001%", err_SS.max() < 0.001,
          f"max={err_SS.max():.5f}%")
    check("FEM uniform CF: max error < 0.001%", err_CF.max() < 0.001,
          f"max={err_CF.max():.5f}%")


# ─────────────────────────────────────────────────────────────────────────────
def test_metrics():
    """Metrics return correct values on known inputs."""
    print("\n8. Metrics")
    from metrics import (relative_frequency_error, mac_score,
                         l2_mode_error, zero_crossing_count)

    # Frequency error
    check("freq_err(100, 100) == 0",      relative_frequency_error(100., 100.) == 0.)
    check("freq_err(101, 100) == 1%",     abs(relative_frequency_error(101., 100.) - 1.0) < 1e-10)

    # MAC — identical functions -> MAC=1
    x = np.linspace(0, 1, 201)
    f = np.sin(np.pi * x)
    check("MAC(f, f) == 1",     abs(mac_score(f, f, x) - 1.0) < 1e-10)
    check("MAC(f, -f) == 1",    abs(mac_score(f, -f, x) - 1.0) < 1e-10)  # sign-insensitive

    # L2 error — identical -> 0
    check("L2(f, f) == 0",      l2_mode_error(f, f, x) < 1e-10)

    # Zero crossings
    phi3 = np.sin(3 * np.pi * x)  # mode 3: 2 interior nodes
    check("zeros(sin(3pi*x)) == 2", zero_crossing_count(phi3) == 2)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Component validation tests")
    print("=" * 50)

    test_analytical_references()
    test_beam_profiles()
    test_bc_ansatz()
    test_rayleigh_quotient_SS()
    test_rayleigh_quotient_CF()
    test_gram_schmidt()
    test_fem_references()
    test_metrics()

    print(f"\n{'='*50}")
    total = PASS + FAIL
    print(f"  Results: {PASS}/{total} passed")
    if FAIL == 0:
        print("  ALL TESTS PASS — ready for GPU training")
    else:
        print(f"  {FAIL} test(s) FAILED — review before training")
    print("=" * 50)
    sys.exit(0 if FAIL == 0 else 1)
