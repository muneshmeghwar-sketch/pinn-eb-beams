# Changelog

## [1.0.0] — 2025

### Initial release
- RQ-GS PINN for modes 1–6, all 4 beam configurations
- Fourier feature embedding with deterministic harmonic frequencies
- Gram-Schmidt exact orthogonalisation (two-pass, double-precision)
- Hard BC ansatz for SS and CF boundary conditions
- Frequency transfer initialisation across modes
- FEM reference solver (150 Hermite elements, validated < 0.001% error)
- Three Jupyter notebooks: baseline, ablation, comparison
- Complete pytest test suite (8 test groups)
- LaTeX table export
