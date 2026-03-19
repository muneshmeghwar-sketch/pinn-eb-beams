# PINN Eigenvalue Solver for Euler-Bernoulli Beams

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for the paper:

> **Physics-Informed Neural Networks for Eigenvalue Analysis of Uniform and Tapered Euler-Bernoulli Beams**
> *[Authors — to be filled before submission]*
> *[Journal — to be determined]*

---

## Overview

This repository implements a **Rayleigh Quotient + Gram-Schmidt (RQ-GS)** Physics-Informed Neural Network that solves the free-vibration eigenvalue problem for Euler-Bernoulli beams:

$$\frac{d^2}{dx^2}\!\left[EI(x)\frac{d^2\varphi}{dx^2}\right] = \omega^2\,m(x)\,\varphi(x), \quad x \in [0,1]$$

The method computes the first **six natural frequencies and mode shapes** for four beam configurations — two beam profiles × two boundary conditions — totalling **24 eigenvalue–eigenfunction pairs**.

### Key contributions

| Contribution | Description |
|---|---|
| **G1** | First PINN study to systematically cover modes 1–6 (prior work stops at mode 1–3) |
| **G2** | First PINN eigenanalysis for tapered beams with $EI=(1-0.4x)^4$, $m=(1-0.4x)^2$ |
| **G3** | Quantitative characterisation of spectral bias degradation vs mode number and Fourier bandwidth |

### Method highlights

- **Rayleigh quotient loss** — reduces autodiff order from 4th to 2nd; eigenvalue $\omega^2$ read off as the converged loss value (no trainable $\lambda$)
- **Gram-Schmidt projection** — exact mass-orthogonalisation at every forward pass (no penalty terms)
- **Hard BC ansatz** — SS: $\Lambda = x(1-x)$; CF: $\Lambda = x^2$; natural BCs emerge automatically from the variational formulation
- **Fourier feature embedding** — deterministic frequencies $b_i = i\pi$ aligned to beam wavenumbers
- **Frequency transfer** — warm-start initialisation from mode $n-1$ for modes 2–6

---

## Beam configurations

| Profile | $EI(x)$ | $m(x)$ |
|---|---|---|
| Uniform | $1$ | $1$ |
| Tapered | $(1-0.4x)^4$ | $(1-0.4x)^2$ |

| BC | Conditions |
|---|---|
| Simply-Supported (SS) | $\varphi(0)=0,\;\varphi''(0)=0,\;\varphi(1)=0,\;\varphi''(1)=0$ |
| Clamped-Free (CF) | $\varphi(0)=0,\;\varphi'(0)=0,\;[EI\varphi'']_{x=1}=0,\;\frac{d}{dx}[EI\varphi'']_{x=1}=0$ |

---

## Repository structure

```
pinn-eb-beams/
├── src/                        # Core library
│   ├── beam_physics.py         # EI/m profiles, BC ansatz, analytical references
│   ├── fem_reference.py        # FEM reference solver (150 Hermite elements)
│   ├── pinn_model.py           # RQ-GS PINN: Fourier embedding, MLP, Gram-Schmidt
│   ├── trainer.py              # Adam → L-BFGS two-stage training engine
│   └── metrics.py              # MAC, L2 error, frequency error, acceptance checks
├── notebooks/
│   ├── notebook_01_baseline.ipynb   # Train all 24 cases; export results
│   ├── notebook_02_ablation.ipynb   # Bandwidth ablation + SF vs RQ comparison
│   └── notebook_03_comparison.ipynb # Final tables, figures, LaTeX export
├── data/
│   └── fem_references.npz      # Pre-computed FEM reference eigenvalues
├── results/                    # CSV outputs (populated after running notebooks)
├── figures/                    # PDF/PNG figures (populated after running notebooks)
├── docs/
│   └── theory.md               # Derivation of the Rayleigh quotient formulation
├── tests/
│   └── test_components.py      # pytest unit tests for all source modules
├── scripts/
│   ├── validate_fem.py         # Standalone FEM validation script
│   └── run_all.sh              # End-to-end shell script for batch runs
├── environment.yml             # Conda environment specification
├── requirements.txt            # pip requirements
└── LICENSE                     # MIT
```

---

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/pinn-eb-beams.git
cd pinn-eb-beams
conda env create -f environment.yml
conda activate pinn-beams
```

Or with pip:

```bash
pip install -r requirements.txt
```

### 2. Verify installation

```bash
python tests/test_components.py
# Expected: All 6 checks PASS
```

### 3. Validate FEM references

```bash
python scripts/validate_fem.py
# Expected: [PASS] Uniform SS — max error < 0.0001%
#           [PASS] Uniform CF — max error < 0.0001%
```

### 4. Run training (GPU recommended)

Open Jupyter and run the notebooks in order:

```
notebooks/notebook_01_baseline.ipynb    ← ~3–5 hours on T4 GPU
notebooks/notebook_02_ablation.ipynb    ← ~4–6 hours on T4 GPU
notebooks/notebook_03_comparison.ipynb  ← ~5 minutes (analysis only)
```

---

## Reference eigenvalues

### Uniform SS (exact: $\omega_n^2 = (n\pi)^4$)

| Mode | $\omega_n^2$ |
|------|-------------|
| 1 | 97.409 |
| 2 | 1 558.545 |
| 3 | 7 890.137 |
| 4 | 24 936.727 |
| 5 | 60 880.682 |
| 6 | 126 242.182 |

### Tapered SS and CF (FEM reference, $n=150$ elements)

| Mode | Tapered SS | Tapered CF |
|------|-----------|-----------|
| 1 | 58.237 | 18.651 |
| 2 | 978.873 | 401.982 |
| 3 | 4 932.977 | 2 635.105 |
| 4 | 15 544.286 | 9 604.458 |
| 5 | 37 884.424 | 25 661.881 |
| 6 | 78 474.156 | 56 602.455 |

---

## Publication thresholds

| Metric | Acceptable | Publication-quality |
|---|---|---|
| Frequency error | < 1% | < 0.5% |
| MAC | > 0.990 | > 0.999 |
| L2 mode error | < 2% | < 0.5% |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{pinn_eb_beams_2025,
  title   = {Physics-Informed Neural Networks for Eigenvalue Analysis of
             Uniform and Tapered Euler-Bernoulli Beams},
  author  = {[Authors]},
  journal = {[Journal]},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
