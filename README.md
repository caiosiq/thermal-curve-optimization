# Curve Matching for Material Inverse Design

This project provides a framework for inverse design of 2D material structures, focusing on optimizing topologies to match specific performance curves or behavioral objectives (such as saturation, gain, or specific power ratios). It is built on top of `jax` for differentiable programming and a custom `matinverse` library for physics simulations.

## Project Overview

The core goal is to automatically design the material distribution (topology) within a defined geometry so that the device's response (e.g., heat flux, current) to varying inputs (e.g., source/gate temperatures or voltages) matches a desired target behavior.

Key capabilities include:
- **Multi-Phase Topology Optimization**: 
    - **Two-Phase**: Distributing two materials (e.g., Silicon and Vacuum).
    - **Three-Phase**: Mixing three materials using dual density fields.
- **Automated Design Management**: The topology system handles parameter bounds, initialization, and projection filters automatically.
- **Custom Objectives**:
    - `CurveMatching`: Match a specific target curve (MSE/MAE).
    - `SaturationObjective`: Uses an "Active Saturation Score" that rewards curves that are both flat (normalized by global slope) and conductive.
    - `GainObjective`: Maximize the control influence of a specific input (e.g., gate) using a softplus-rectified inverse contrast ratio.
    - `PowerRatioObjective`: Optimize the ratio of fluxes between different ports.
    - `NonVacuumObjective`: Penalizes designs where the current drops below a specified threshold, ensuring the device remains "ON".
    - `WeightedSumObjective`: Combines multiple objectives with specified weights.
- **Differentiable Simulation**: Uses JAX-based simulations (`matinverse` Fourier solvers) to enable gradient-based optimization.

## Directory Structure

```text
curve-matching/
├── demo_curve_matching.py    # Main demonstration script showing the full workflow
├── src/                      # Core source code
│   ├── design_objectives.py  # Definitions of objective functions (Saturation, Gain, CurveMatching, etc.)
│   ├── optimization_manager.py # Manages the optimization loop (CCSAQ) and delegates to topology
│   ├── simulation.py         # Interfaces with the physics solver (matinverse)
│   ├── topology.py           # Material distribution logic (TwoPhase, ThreePhase) with internal projection
│   ├── materials.py          # Material property definitions (Silicon, Vacuum, etc.)
│   ├── ports.py              # Port definitions for boundary conditions
│   ├── inputs.py             # Input parameter space management
│   └── visualization.py      # Plotting and visualization utilities
└── transistor/               # Jupyter notebooks for specific device experiments and analysis
```

## Dependencies

- **Python 3.x**
- **JAX** (`jax`, `jax.numpy`)
- **NumPy**
- **Matplotlib**
- **matinverse** (Local/Custom library for physics simulations)
- **Equinox** (Optional, for tree manipulation)

## Usage

To run the main demonstration which optimizes a transistor-like structure for saturation and gain:

```bash
python demo_curve_matching.py
```

This script will:
1. Setup a 2D geometry with Source, Drain, and Gate ports.
2. Define a simulation involving Silicon and Vacuum (`TwoPhaseTopology`).
3. Define objectives: Active Saturation at the Drain, Gain from the Gate, and a Power Ratio constraint, combined via `WeightedSumObjective`.
4. Run the optimization loop using `CCSAQ_Optimizer`.
5. Save the results (loss history, final topology, and performance curves) to `optimization_results.png`.

## Core Modules

### `src/topology.py`
The central hub for defining the design space. It:
- Defines the material distribution strategies:
    - `TwoPhaseTopology`: Mixes two materials using a single density field.
    - `ThreePhaseTopology`: Mixes three materials using two density fields.
- **Handles Projection**: Applies lengthscale constraints or other filters internally via `get_kappa_map`.
- **Manages Variables**: Automatically initializes density variables (`rhos`) and material parameters, providing bounds to the optimizer.

### `src/optimization_manager.py`
Orchestrates the optimization process. It delegates variable preparation and projection to the `Topology` system. It manages the `CCSAQ` optimizer loop, scheduling `beta` (projection strength) and `epsilon` (convergence) parameters. It also provides helper functions to create loss functions compatible with JAX JIT.

### `src/design_objectives.py`
Contains the logic for calculating loss values. Key objectives include:
- **`SaturationObjective`**: Rewards segments that are locally flat while maintaining a minimum current.
- **`GainObjective`**: Optimizes for a large contrast between min and max current.
- **`PowerRatioObjective`**: Constrains or optimizes the ratio of power between two ports.
- **`NonVacuumObjective`**: Ensures the device maintains a minimum level of conductivity (is not "off" or vacuum-like).
- **`CurveMatching`**: Standard MSE/MAE matching against a target curve.

### `src/simulation.py`
Handles the interaction with the underlying physics engine (`matinverse`). It:
- Manages geometry and boundary conditions (including radiation loss).
- Runs the forward simulation using `Fourier` solvers.
- Computes fluxes at specified ports based on simulation fields.
