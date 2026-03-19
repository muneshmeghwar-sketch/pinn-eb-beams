"""
pinn-eb-beams
=============
Physics-Informed Neural Network eigenvalue solver for Euler-Bernoulli beams.

Modules
-------
beam_physics  : EI/m profiles, BC ansatz constructors, analytical references
fem_reference : High-accuracy FEM reference solver (150 Hermitian elements)
pinn_model    : RQ-GS PINN — Fourier embedding, MLP backbone, Gram-Schmidt
trainer       : Two-stage Adam → L-BFGS training engine
metrics       : MAC, L2 error, frequency error, acceptance criteria
"""
from .beam_physics  import BEAM_PROFILES, ANSATZ, analytical_uniform_SS, analytical_uniform_CF
from .fem_reference import solve_fem, generate_all_references
from .pinn_model    import PINNEigensolver, FourierEmbedding, frequency_transfer_init
from .trainer       import TrainConfig, train_mode
from .metrics       import (relative_frequency_error, mac_score, l2_mode_error,
                             orthogonality_residual, THRESHOLDS)

__version__ = "1.0.0"
__all__ = [
    "BEAM_PROFILES", "ANSATZ",
    "analytical_uniform_SS", "analytical_uniform_CF",
    "solve_fem", "generate_all_references",
    "PINNEigensolver", "FourierEmbedding", "frequency_transfer_init",
    "TrainConfig", "train_mode",
    "relative_frequency_error", "mac_score", "l2_mode_error",
    "orthogonality_residual", "THRESHOLDS",
]
