# Optional helper scripts

These scripts are not required to run the prediction pipeline. Use them only if you need to generate GQD input structures from scratch or retrain the GNN model.

---

## scripts/generate_GQD_structures.py

Generates POSCAR/CONTCAR structure files for all non-linear polycyclic benzenoid hydrocarbons (PAHs) of a given ring size.

### Configuration

Open `config.py` at the project root and set:

- `N` — number of benzene rings (default: `4`)
- `OUTDIR` — output directory for the generated structure files (default: `'GQD_structures'`)

### Usage

Run from the project root:

```bash
python scripts/generate_GQD_structures.py
```

Output files are written to `OUTDIR/` as `pah_<N>_<i>.CONTCAR` (one file per unique non-linear isomer). These files can be used directly as input to the prediction pipeline by setting `STRUCTURE_FILE` in `config.py` (e.g. `'GQD_structures/pah_4_0.CONTCAR'`).

---

## scripts/train/

Retrains the GNN model from scratch using DFT-calculated adsorption energies in `data/`. Not needed for prediction — the bundled `GQD-AdsNet_model.pth` is used by default.

### Usage

Run from the project root:

```bash
python scripts/train/main.py
```

Output: `GQD-AdsNet_model.pth` and training plots (`losses.pdf`, `parity_by_metal.pdf`, etc.) written to the current working directory. To use the retrained model for prediction, update `CHECKPOINT_PATH` in `config.py`.
