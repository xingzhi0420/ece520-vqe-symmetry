# Symmetry-preserving circuit design for VQE

ECE 520 — Quantum Engineering, Xingzhi Dai.

Complete final Python implementation and simulation data for a six-spin XXZ
ground-state calculation. Compare Ry+CNOT and magnetization-conserving exchange
circuits at the same CNOT and energy-evaluation budgets.

## Physical model and controls
- Open 2 x 3 lattice, seven nearest-neighbor edges; H = sum(XX + YY + 1.5 ZZ), J=1.
- Exact ground energy: -14.780355323221881 J, in the three-excitation sector.
- Initial excitations on qubits 1, 3, 5.
- COBYLA, at most 150 energy evaluations per ideal optimization; seeds 520–522.
- Initial angles: Normal(0,0.5 rad), rhobeg=0.5, tol=1e-6.
- Compilation uses u,cx, optimization level 3 and seed_transpiler=520.
- Equal CNOT counts are checked after compilation; parameter counts, single-qubit
  counts and compiled depths are recorded, rather than assumed equal.

## Experiments and data
The complete raw CSV/JSON data are in `data.zip`. Run `python unpack_data.py` once
to restore the documented `results/` directories. Code is provided as individual
Python files at the repository root.

1. `results/`: final 6/12/18-CNOT ideal trials and every energy evaluation;
   CNOT-noise and single-qubit-noise scans; separate 12-CNOT noisy-objective runs.
2. `results/fixed_noise_depth/`: final 12/18/24/30/36/48-CNOT depth experiment,
   including all 36 final parameter vectors, 5,400 ideal energy evaluations,
   frozen-angle noisy energies, settings, summaries and validation results.

In the depth experiment, three independent ideal optimizations are used per family
and CNOT count. The best ideal-trained angles are then frozen. Gate-local
depolarizing parameters are 0.005 after CNOT and 0.0005 after single-qubit u gates.
The 12/18-CNOT ideal records are reused under identical settings; all 36 noisy
expectations were recomputed. No noisy optimization is performed in this experiment.

Density-matrix noise evaluation is deterministic. The three trials refer to ideal
optimization initializations, not independent noisy measurement shots.
Relative energy error is `(E-E0)/abs(E0)`; multiply by 100 for percent.

## Reproduce
Use Python 3.12. Install the recorded dependency versions:

```bash
python -m pip install -r requirements.txt
python unpack_data.py
python verify_saved_results.py
python verify_fixed_noise.py
```

Reproduce all 18 initial ideal trials, then the original scans and separate noisy
optimizations:

```bash
python rerun_ideal.py
python complete_experiments.py
python dense_noise_scan.py
python validate_results.py
```

Recompute the fixed-angle depth experiment and its plot:

```bash
python run_fixed_noise.py
python plot_fixed_noise.py
```

The default depth runner reuses saved ideal records and reevaluates noise. To
recompute all 36 ideal optimizations first:

```bash
python run_fixed_noise.py --rerun
```

Computations overwrite corresponding results. Keep a clean checkout for the
original saved data. Only final accepted circuit designs and records are included;
there are no exploratory circuit variants, slide builders or report-formatting scripts.

## Scope
All results are simulations, not hardware measurements. The noise model includes
gate-local depolarization, with no readout, shot-noise or idle-time model.
Three-seed summaries describe the tested settings and optimization budget.
