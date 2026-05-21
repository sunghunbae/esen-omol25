"""
run_uma.py — Geometry optimisation with UMA-S (uma-s-1p2)

HuggingFace token is REQUIRED.
  • Request access : https://huggingface.co/facebook/UMA
  • Generate token : https://huggingface.co/settings/tokens
  • Pass at runtime: docker run -e HF_TOKEN=<token> ...

Usage:
    python run_uma.py [molecule.xyz]

Environment:
    FAIRCHEM_DEVICE   cuda | cpu  (default: auto-detect; GPU strongly recommended)
    HF_TOKEN          HuggingFace read token
    UMA_TASK          omol | omat | odac | oc20 | omc  (default: omol)
"""

import os, sys, time, logging
import torch
from ase.io import read, write
from ase.optimize import LBFGS
from fairchem.core import pretrained_mlip, FAIRChemCalculator

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

XYZ_INPUT = sys.argv[1] if len(sys.argv) > 1 else "example_molecule.xyz"
DEVICE    = os.getenv("FAIRCHEM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
TASK      = os.getenv("UMA_TASK", "omol")   # "omol" for drug-like small molecules

if not os.getenv("HF_TOKEN"):
    log.error(
        "HF_TOKEN environment variable is not set.\n"
        "  1. Request UMA access at https://huggingface.co/facebook/UMA\n"
        "  2. Generate a token at https://huggingface.co/settings/tokens\n"
        "  3. Re-run with:  docker run -e HF_TOKEN=<token> ..."
    )
    sys.exit(1)

def main():
    mol = read(XYZ_INPUT)
    log.info(f"Input: {mol.get_chemical_formula()}, {len(mol)} atoms → device: {DEVICE}, task: {TASK}")

    # uma-s-1p2 is the latest UMA-S checkpoint (May 2025)
    predictor = pretrained_mlip.get_predict_unit(
        "uma-s-1p2",
        device=DEVICE,
        # inference_settings="turbo",   # lock system size for faster batched inference
    )
    calc = FAIRChemCalculator(predictor, task_name=TASK)

    mol.info["charge"] = 0
    mol.info["spin"]   = 1   # 2S+1 = 1 → singlet
    mol.calc = calc

    t0 = time.time()
    opt = LBFGS(mol, trajectory="uma_opt.traj", logfile="uma_opt.log")
    opt.run(fmax=0.05, steps=500)
    elapsed = time.time() - t0

    e  = mol.get_potential_energy()
    fx = mol.get_forces()

    log.info(f"Converged in {opt.nsteps} steps ({elapsed:.1f} s)")
    log.info(f"Energy : {e:.6f} eV  |  {e*23.0609:.4f} kcal/mol")
    log.info(f"Max |F|: {fx.max():.4f} eV/Å")
    write("uma_opt.xyz", mol)
    log.info("Saved → uma_opt.xyz")

if __name__ == "__main__":
    main()
