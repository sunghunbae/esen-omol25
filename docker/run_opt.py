"""
run_opt.py — Geometry optimisation & energy evaluation with
             eSEN-OMol25-sm-conserving and UMA-S via FAIRChem V2 + ASE

Usage (inside container):
    python /workspace/run_opt.py [molecule.xyz]

Environment variables:
    FAIRCHEM_DEVICE   cuda | cpu  (default: cuda if available)
    HF_TOKEN          Required for UMA; not needed for eSEN
    RUN_UMA           1 | 0       (default: 1 if HF_TOKEN set)

Both models output:
    - Optimised geometry (.xyz)
    - Final single-point energy (eV)
    - Forces on each atom (eV/Å)
"""

import os
import sys
import time
import logging

import torch
from ase.io import read, write
from ase.optimize import LBFGS
from fairchem.core import pretrained_mlip, FAIRChemCalculator

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
XYZ_INPUT  = sys.argv[1] if len(sys.argv) > 1 else "example_molecule.xyz"
DEVICE     = os.getenv("FAIRCHEM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
HF_TOKEN   = os.getenv("HF_TOKEN", "")
RUN_UMA    = os.getenv("RUN_UMA", "1" if HF_TOKEN else "0") == "1"

FMAX       = 0.05    # eV/Å — convergence criterion
MAX_STEPS  = 500     # max optimiser steps

# ── Helper ────────────────────────────────────────────────────────────────────
def optimise(atoms, calculator, label: str, fmax: float = FMAX, steps: int = MAX_STEPS):
    """Run LBFGS geometry optimisation and return (optimised atoms, energy eV)."""
    atoms = atoms.copy()
    atoms.info.setdefault("charge", 0)
    atoms.info.setdefault("spin", 1)          # 2S+1; 1 = singlet / closed shell
    atoms.calc = calculator

    log.info(f"[{label}] Starting optimisation on {DEVICE} | fmax={fmax} eV/Å")
    t0 = time.time()

    traj_file = f"{label}_opt.traj"
    opt = LBFGS(atoms, trajectory=traj_file, logfile=f"{label}_opt.log")
    converged = opt.run(fmax=fmax, steps=steps)

    energy = atoms.get_potential_energy()   # eV
    forces = atoms.get_forces()             # eV/Å
    elapsed = time.time() - t0

    status = "converged" if converged else "NOT converged (max steps reached)"
    log.info(f"[{label}] {status} in {opt.nsteps} steps ({elapsed:.1f} s)")
    log.info(f"[{label}] Final energy : {energy:.6f} eV  ({energy * 23.0609:.4f} kcal/mol)")
    log.info(f"[{label}] Max force    : {forces.max():.4f} eV/Å")

    out_xyz = f"{label}_opt.xyz"
    write(out_xyz, atoms)
    log.info(f"[{label}] Optimised geometry saved → {out_xyz}")

    return atoms, energy


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info(f"Reading input: {XYZ_INPUT}")
    mol = read(XYZ_INPUT)
    log.info(f"System: {len(mol)} atoms | formula: {mol.get_chemical_formula()}")

    results = {}

    # ── 1. eSEN-OMol25-sm-conserving ─────────────────────────────────────────
    # Publicly available checkpoint; no HF token required.
    # Trained at ωB97M-V/def2-TZVPD level on 100M+ conformations.
    # "conserving" = energy-conserving (gradient of energy → forces),
    #                more stable than direct-force prediction for MD.
    log.info("=" * 60)
    log.info("Model 1: eSEN-OMol25-sm-conserving")
    log.info("=" * 60)

    esen_predictor = pretrained_mlip.get_predict_unit(
        "esen-sm-conserving-all-omol",
        device=DEVICE,
    )
    esen_calc = FAIRChemCalculator(esen_predictor, task_name="omol")
    _, esen_energy = optimise(mol, esen_calc, label="eSEN")
    results["eSEN"] = esen_energy

    # ── 2. UMA-S ─────────────────────────────────────────────────────────────
    # Gated model: requires HuggingFace token with access to facebook/UMA.
    # MoLE architecture trained across OMol25, OC20, ODAC23, OMat24.
    # Use task_name="omol" for small organic/drug-like molecules.
    if RUN_UMA:
        if not HF_TOKEN:
            log.warning("HF_TOKEN not set — skipping UMA.")
        else:
            log.info("=" * 60)
            log.info("Model 2: UMA-S (uma-s-1p2)")
            log.info("=" * 60)

            uma_predictor = pretrained_mlip.get_predict_unit(
                "uma-s-1p2",
                device=DEVICE,
                # inference_settings="turbo"   # uncomment to lock to first system size
                                                # (faster, but breaks variable-size batches)
            )
            uma_calc = FAIRChemCalculator(uma_predictor, task_name="omol")
            _, uma_energy = optimise(mol, uma_calc, label="UMA-S")
            results["UMA-S"] = uma_energy
    else:
        log.info("Skipping UMA-S (set RUN_UMA=1 and provide HF_TOKEN to enable).")

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("Summary of final energies")
    log.info("=" * 60)
    for name, e in results.items():
        log.info(f"  {name:10s}  {e:+.6f} eV  ({e * 23.0609:+.4f} kcal/mol)")

    if len(results) == 2:
        delta = abs(results["eSEN"] - results["UMA-S"])
        log.info(f"  ΔE(eSEN–UMA)  {delta:.4f} eV  ({delta * 23.0609:.4f} kcal/mol)")


if __name__ == "__main__":
    main()
