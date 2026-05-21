# FAIRChem NNPs — Docker Setup

Geometry optimisation and DFT-comparable energy evaluation using
**eSEN-OMol25-sm-conserving** and **UMA-S** via Meta FAIR's
[fairchem-core](https://github.com/facebookresearch/fairchem) V2.

Both models are trained at the **ωB97M-V / def2-TZVPD** level of theory
(the OMol25 dataset) — the same functional used by Psi4 in your current
reactivity pipeline.

---

## Files

```
├── Dockerfile.combined      # Both models in one image
├── Dockerfile.esen          # eSEN only (no HF token required)
├── Dockerfile.uma           # UMA-S only (HF token required)
├── docker-compose.yml       # Compose services for all three variants
└── scripts/
    ├── run_opt.py           # Combined runner (eSEN + UMA-S, comparison)
    ├── run_esen.py          # eSEN standalone runner
    ├── run_uma.py           # UMA-S standalone runner
    └── example_molecule.xyz # Test geometry (acetamide fragment)
```

---

## Model Quick Reference

| Model | FAIRChem name | Gated? | Approx. size | Best for |
|---|---|---|---|---|
| eSEN-OMol25-sm-conserving | `esen-sm-conserving-all-omol` | No | ~200 MB | Single-dataset organic mol opt |
| UMA-S | `uma-s-1p2` | **Yes** | ~2 GB | Multi-domain, broadest coverage |

---

## Prerequisites

- Docker + NVIDIA Container Toolkit (for GPU)
- For UMA-S: HuggingFace account + approved access to `facebook/UMA`
  - Request: <https://huggingface.co/facebook/UMA>
  - Token: <https://huggingface.co/settings/tokens>

---

## Quick Start

### eSEN (no token needed)

```bash
# Build
docker build -t esen-omol25:latest -f Dockerfile.esen .

# Run on GPU
docker run --gpus all \
  -v $(pwd)/work:/workspace \
  esen-omol25:latest \
  python /workspace/run_esen.py my_warhead.xyz

# Run on CPU (WSL2 without GPU passthrough)
docker run \
  -e FAIRCHEM_DEVICE=cpu \
  -v $(pwd)/work:/workspace \
  esen-omol25:latest \
  python /workspace/run_esen.py my_warhead.xyz
```

### UMA-S (token required)

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxx

docker build -t uma-s:latest -f Dockerfile.uma .

docker run --gpus all \
  -e HF_TOKEN=$HF_TOKEN \
  -v $(pwd)/work:/workspace \
  -v $(pwd)/hf_cache:/root/.cache/huggingface \  # persist the ~2 GB checkpoint
  uma-s:latest \
  python /workspace/run_uma.py my_warhead.xyz
```

### Combined comparison

```bash
docker build -t fairchem-nnp:latest -f Dockerfile.combined .

docker run --gpus all \
  -e HF_TOKEN=$HF_TOKEN \
  -v $(pwd)/work:/workspace \
  fairchem-nnp:latest \
  python /workspace/run_opt.py my_warhead.xyz
```

---

## Input Format

ASE-readable XYZ file. Charge and spin are set programmatically in the
runner scripts (`atoms.info["charge"]`, `atoms.info["spin"]`). To override,
pass a multi-line XYZ with the comment line formatted as:

```
charge=0 spin=1
```

or edit the `atoms.info` dict in the runner before the `.calc` assignment.

---

## Output

For each model:
- `<model>_opt.xyz` — optimised geometry (ASE extended XYZ)
- `<model>_opt.traj` — full ASE trajectory (viewable with `ase gui`)
- `<model>_opt.log` — LBFGS step log
- Console output: energy (eV + kcal/mol), max force, wall time

---

## Notes for covalent warhead workflow

- **task_name must be `"omol"`** for isolated small molecules (not `"omat"` or `"oc20"`).
- For transition state searches with autodE, attach the calculator via
  `autode.wrappers.FAIRChemCalc` or pass pre-optimised geometries; direct TS
  search with eSEN/UMA requires a saddle-point optimizer (e.g. Sella + ASE).
- The `conserving` variant of eSEN derives forces as `−∇E`, making it
  energy-conserving — preferred for MD and geometry opt over direct-force models.
- UMA-S `"turbo"` mode locks the model to the first seen system size;
  avoid it when processing a library of molecules with varying atom counts.
- WSL2: if running CPU-only, add `--cpus=$(nproc)` to avoid throttling.
