"""
validate_fem.py
===============
Standalone script: regenerate FEM reference values and validate against
analytical solutions for uniform beams.

Run from repository root:
    python scripts/validate_fem.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np

from fem_reference import generate_all_references, validate_fem_vs_analytical
from beam_physics  import check_tapered_below_uniform

if __name__ == "__main__":
    refs   = generate_all_references(n_elem=150)
    passed = validate_fem_vs_analytical(refs, tol_pct=0.001)

    # Physical checks
    check_tapered_below_uniform(refs["tapered_SS"]["omega2"],
                                refs["uniform_SS"]["omega2"], "SS")

    # Save
    save_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'fem_references.npz')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_dict = {}
    for k, v in refs.items():
        save_dict[f"{k}_omega2"] = v["omega2"]
        save_dict[f"{k}_phi"]    = v["phi"]
    np.savez(save_path, **save_dict)
    print(f"\nSaved → {save_path}")
    print("Overall:", "PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)
