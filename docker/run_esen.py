"""
run_esen.py — Geometry optimisation with eSEN-OMol25-sm-conserving

No HuggingFace token required; checkpoint is publicly accessible.

Usage:
    python run_esen.py [molecule.xyz]

Environment:
    FAIRCHEM_DEVICE   cuda | cpu  (default: auto-detect)
"""

import os, sys, time, logging
import torch
from ase.io import read, write
from ase.optimize import LBFGS
# from fairchem.core import pretrained_mlip, FAIRChemCalculator
from fairchem.core import FAIRChemCalculator
from fairchem.core.units.mlip_unit import load_predict_unit

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

XYZ_INPUT = sys.argv[1] if len(sys.argv) > 1 else "methyl_thiol.xyz"
DEVICE    = os.getenv("FAIRCHEM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

def main():
    mol = read(XYZ_INPUT)
    log.info(f"Input: {mol.get_chemical_formula()}, {len(mol)} atoms → device: {DEVICE}")

    # predictor = pretrained_mlip.get_predict_unit(
    #     "esen-sm-conserving-all-omol",
    #     device=DEVICE,
    # )
    predictor = load_predict_unit(
        path="esen_sm_conserving_all.pt",  # path inside container
        device=DEVICE,
    )
    calc = FAIRChemCalculator(predictor, task_name="omol")

    mol.info["charge"] = 0
    mol.info["spin"]   = 1   # 2S+1
    mol.calc = calc

    t0 = time.time()
    opt = LBFGS(mol, trajectory="esen_opt.traj", logfile="esen_opt.log")
    opt.run(fmax=0.05, steps=500)
    elapsed = time.time() - t0

    e  = mol.get_potential_energy()
    fx = mol.get_forces()

    log.info(f"Converged in {opt.nsteps} steps ({elapsed:.1f} s)")
    log.info(f"Energy : {e:.6f} eV  |  {e*23.0609:.4f} kcal/mol")
    log.info(f"Max |F|: {fx.max():.4f} eV/Å")
    write("esen_opt.xyz", mol)
    log.info("Saved → esen_opt.xyz")

if __name__ == "__main__":
    main()
