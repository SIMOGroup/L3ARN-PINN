# L3ARN-PINN
A physics-informed neural network framework for solving inverse problems in partial differential equations (PDEs)

[![Python](https://img.shields.io/badge/Python-3.11%20recommended-blue)](#computational-environment)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.compstruc.2026.108600-blue)](https://doi.org/10.1016/j.compstruc.2026.108600)

PyTorch implementation of L3ARN-PINN, a noise-aware normalized physics-informed neural network with cubic data-driven loss for robust inverse structural problems.

The repository contains numerical experiments for identifying Young's modulus (`E`) and load parameters (`q`) from noisy measurements. The benchmarks cover Euler–Bernoulli beams, Timoshenko beams, simply supported plates, and plane-stress elasticity. Additional experiments investigate the robustness of L3ARN-PINN under different noise distributions.

**Associated paper:** [A noise-aware normalized physics-informed neural network with cubic data-driven loss for robust inverse structural problems](https://doi.org/10.1016/j.compstruc.2026.108600), *Computers & Structures*.

## Installation

Clone the repository:

```bash
git clone [https://github.com/yenngoc1809/L3ARN_PINN.git](https://github.com/SIMOGroup/L3ARN-PINN.git)
cd L3ARN_PINN
```

Install the required dependencies using:

```bash
pip install -r requirements.txt
```

Python 3.11 is recommended.

For local execution, install the appropriate CPU or CUDA version of PyTorch for your hardware by following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

For a CPU-only environment, PyTorch can be installed before the remaining dependencies using:

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The scripts automatically use CUDA when available and otherwise run on the CPU.

## Computational environment

The direct dependencies used for local validation are specified in [requirements.txt](requirements.txt).

| Software | Version |
| --- | --- |
| Python | 3.11 (recommended) |
| PyTorch | 2.13.0 |
| NumPy | 2.2.6 |
| pandas | 2.3.3 |
| SciPy | 1.15.3 |
| Matplotlib | 3.10.9 |

Previous validation covered Python 3.11 and 3.12 on Linux with CPU PyTorch, and Python 3.10.11 on Windows.

These versions correspond to the local code-validation environment and do not necessarily represent the original computational environment used in the paper.

Compatible PyTorch builds depend on the operating system, Python version, and available hardware.

## Models and experiments

The repository includes the following inverse structural problems:

| Script | Benchmark | Identified quantity | Measurement fields |
| --- | --- | --- | --- |
| [L3ARNPINN_EBeam.py](L3ARNPINN_EBeam.py) | Euler–Bernoulli beam | Constant `E` | Deflection `u` |
| [L3ARNPINN_Timoshenko.py](L3ARNPINN_Timoshenko.py) | Timoshenko beam | Constant `E` | Deflection `w`, rotation `psi` |
| [L3ARNPINN_ssplate.py](L3ARNPINN_ssplate.py) | Simply supported plate | Constant `E` | Deflection `w` |
| [L3ARNPINN_ennssplate.py](L3ARNPINN_ennssplate.py) | Simply supported plate with an auxiliary modulus network | Field `E(x, y)`, evaluated against a constant reference | Deflection `w` |
| [L3ARNPINN_Planestress.py](L3ARNPINN_Planestress.py) | Plane-stress elasticity | Constant `E` | Displacements `u`, `v` |
| [L3ARNPINN_q_EBeam.py](L3ARNPINN_q_EBeam.py) | Euler–Bernoulli beam | Constant `q`, with known `E` | Deflection `u` |
| [L3ARNPINN_q_Timo.py](L3ARNPINN_q_Timo.py) | Timoshenko beam | Constant `q`, with known `E` | Deflection `w`, rotation `psi` |

The [noisetest/](noisetest/) directory contains additional Euler–Bernoulli beam experiments for identifying Young's modulus under alternative noise distributions:

- Truncated Lévy distribution.
- Lognormal distribution.
- Weibull distribution.

## Input data

The [data/](data/) directory contains 16 CSV datasets corresponding to four structural benchmarks, with 50, 100, 150, and 200 measurement points for each benchmark.

The datasets provide reference displacement and, where applicable, rotation fields for the inverse identification experiments.

| Dataset | Required columns (in order) |
| --- | --- |
| Euler–Bernoulli beam | `x, u_exact` |
| Timoshenko beam | `x, w_exact, psi_exact` |
| Simply supported plate | `x, y, w_exact` |
| Plane-stress elasticity | `x, y, u_exact, v_exact` |

The plate datasets also contain an additional `q_exact` column.

Input data must be consistent with the geometry, boundary conditions, and physical units specified in the corresponding script.

Detailed dataset formats and input requirements are provided in [data/README.md](data/README.md).

## Running experiments

Run the following commands individually from the repository root.

### Material parameter identification

```bash
python L3ARNPINN_EBeam.py
python L3ARNPINN_Timoshenko.py
python L3ARNPINN_ssplate.py
python L3ARNPINN_ennssplate.py
python L3ARNPINN_Planestress.py
```

### Load parameter identification

```bash
python L3ARNPINN_q_EBeam.py
python L3ARNPINN_q_Timo.py
```

### Robustness under different noise distributions

```bash
python noisetest/L3ARNPINN_EBeam_Levy.py
python noisetest/L3ARNPINN_EBeam_Lognormal.py
python noisetest/L3ARNPINN_EBeam_Weibull.py
```

Each command executes the complete experimental sweep configured in the corresponding script.

Some scripts display figures after training. For execution in a headless environment, set the environment variable `MPLBACKEND` to `Agg`.

## Configuration

The experimental settings are defined within the `if __name__ == "__main__":` block of each script.

The main configurable parameters are:

| Parameter | Description |
| --- | --- |
| `sizes` | Number of measurement points |
| `noise_list` | Relative-noise multipliers |
| `seed_list` | Random seeds for independent runs |
| `N_f` | Number of collocation points |
| `layers_state` | Neural network architecture (layer widths) |
| `n_iter` | Optimizer iterations per run |
| `n_iter_adam` | Iteration setting in `L3ARNPINN_q_EBeam.py` |
| `output_path` | Output checkpoint path |

For a preliminary run, users may reduce the experimental sweep to one available sample size, one noise level, and one random seed.

The auxiliary modulus-network experiment also includes `pretrain_iter`, `warmup`, `lr1`, and `lr2`. Ensure that `warmup <= n_iter`.

Most scripts generate noisy observations using multiplicative perturbations:

```python
observed = clean * (1 + noise_level * samples)
```

Here, `noise_level` represents a relative-noise multiplier rather than the resulting standard deviation.

The Lévy, lognormal, and Weibull samples used in the additional experiments are nonnegative, resulting in one-sided relative perturbations.

## Results and checkpointing

Experimental results are saved as pickle (`.pkl`) files, such as `l3arnpinn_ebeam.pkl` and `full_results_*.pkl`.

Depending on the selected experiment, the saved results include:

- Experimental configurations.
- Loss and convergence histories.
- Identified material or load parameters.
- Relative identification errors.
- Training data and predicted solution fields.
- Physics residuals and model states.
- Statistical summaries across repeated runs.

When rerunning the same experimental configuration, completed cases are automatically skipped.

The checkpointing mechanism resumes the experimental sweep rather than an interrupted optimizer step. A new output filename should be used when modifying experimental settings.

The scripts also include evaluation and, where implemented, plotting routines.

Generated checkpoints are excluded from version control. Only load pickle files from trusted sources.

## Reproducibility

To facilitate reproducibility, the repository provides the input datasets, experimental configurations, random seeds, and dependency specifications.

Users should retain the repository commit, physical parameters, software versions, and computational device when reproducing or extending the experiments.

The local computational environment can be recorded using:

```bash
git rev-parse HEAD
python --version
pip freeze > requirements-local.txt
```

Minor numerical differences may occur across different hardware, software versions, and computational devices, even when identical random seeds are used.

## Repository structure

```text
L3ARN_PINN/
├── L3ARNPINN_EBeam.py
├── L3ARNPINN_Timoshenko.py
├── L3ARNPINN_ssplate.py
├── L3ARNPINN_ennssplate.py
├── L3ARNPINN_Planestress.py
├── L3ARNPINN_q_EBeam.py
├── L3ARNPINN_q_Timo.py
├── noisetest/
│   ├── L3ARNPINN_EBeam_Levy.py
│   ├── L3ARNPINN_EBeam_Lognormal.py
│   └── L3ARNPINN_EBeam_Weibull.py
├── data/
│   ├── EB_inverse_data/
│   ├── Timoshenko_inverse_data/
│   ├── SSPlate_inverse_data/
│   ├── PlaneStress_inverse_data/
│   └── README.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Citation

If you use L3ARN-PINN in your research, please cite the associated paper:

Yen-Ngoc Nguyen, Thang Le-Duc, Ngoc H. Tran, Jaehong Lee, Dong Qian, and H. Nguyen-Xuan.

**A noise-aware normalized physics-informed neural network with cubic data-driven loss for robust inverse structural problems.**

*Computers & Structures*, Article 108600.

- ScienceDirect: https://www.sciencedirect.com/science/article/pii/S0045794926005043
- DOI: https://doi.org/10.1016/j.compstruc.2026.108600
