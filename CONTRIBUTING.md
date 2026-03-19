# Contributing

Contributions are welcome. Please open an issue before submitting a pull request.

## Setup

```bash
git clone https://github.com/<your-username>/pinn-eb-beams.git
cd pinn-eb-beams
conda env create -f environment.yml
conda activate pinn-beams
```

## Running tests

```bash
python tests/test_components.py
```

All 8 test groups must pass before submitting a PR.

## Code style

- Type hints on all public functions
- Docstrings on all modules and public functions
- Line length ≤ 100 characters
