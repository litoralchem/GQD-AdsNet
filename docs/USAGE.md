# Usage Guide

This guide describes how to use GQD-AdsNet to generate GQD structures, build adsorption site graphs, and predict adsorption energies.

---

## 1. Train the model (optional)

To reproduce the results, run the main pipeline from the project root. This performs a train/validate/test split and saves the best model as `GQD-AdsNet_model.pth`. The required data is provided in `data/`.

```bash
python scripts/train/main.py
```

---

## 2. Predict adsorption energies on new GQDs

### Configuration

Ready-made templates for each workflow are provided in [`examples/`](../examples/). Copy the relevant file to the project root as `config.py` and edit the paths.

Before running any pipeline script, open `config.py` at the project root and set:

- `STRUCTURE_FILE` — relative or absolute path to your structure file (required, no default), e.g. `'GQD_structures/pah_4_0.CONTCAR'`. Accepts any ASE-supported format (POSCAR/CONTCAR, CIF, XYZ, …). The filename stem is used as the system ID in all output filenames.
- `METAL_JSON` — metal to use (default: `Pd.json`; also available: `Pt.json`, `Rh.json`, `Ir.json`)
- `CHECKPOINT_PATH` — trained model checkpoint (default: bundled `GQD-AdsNet_model.pth`)

All output paths are auto-derived from `STRUCTURE_FILE` and `METAL_JSON` and written under a single run directory:

```
<sid>_<metal>/            e.g.  pah_4_0_Pd/
├── graphs/               generated .pt graph files
├── predictions.csv       predicted adsorption energies
└── energy_maps/
    ├── energy_map.png
    └── energy_map.pdf
```

Running the pipeline twice on the same structure with different metals (e.g. Pd then Pt) produces separate, non-conflicting output trees (`pah_4_0_Pd/` and `pah_4_0_Pt/`).

---

### Step 1 — Generate adsorption site graphs from a structure file

Given a GQD structure file in any ASE-supported format and a metal, this script systematically places the metal at every top, bridge, and hollow adsorption site and generates the corresponding `.pt` graph files:

```bash
python generate_all_ads_sites.py
```

Output: `<sid>_<metal>/graphs/*.pt`

If you do not have a GQD structure file yet, see [`scripts/README.md`](../scripts/README.md) for a helper script that generates them from scratch.

### Step 2 — Predict adsorption energies

```bash
python predict_energies.py
```

Output: `<sid>_<metal>/predictions.csv`

### Step 3 (optional) — Visualize the adsorption energy map

```bash
python plot_map_eads.py
```

Output: `<sid>_<metal>/energy_maps/energy_map.{png,pdf}`

---

## 3. Predict adsorption energies on existing GQD-M graphs

If you already have a GQD-M system represented as a `.pt` graph file, you can predict its adsorption energy directly using `predict_energies.py`, as long as the graph meets the input requirements.

### Input requirements

Each node in the graph must have the following **7 features**:

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | log(Z) | Logarithm of the atomic number |
| 1 | Electron affinity | In eV |
| 2 | Internal/external indicator | 0 = internal, 1 = edge |
| 3 | Hydrogen-connectivity indicator | 0 = no H connection, 1 = H connection |
| 4 | Group | Periodic table group |
| 5 | Period | Periodic table period |
| 6 | Distance to metal | 1 / (1 + [(x_vi - x_M)² + (y_vi - y_M)² + (z_vi - z_M)²]) |

Place your `.pt` files in a folder and set `STRUCTURE_FILE` in `config.py` so that `GRAPHS_DIR` resolves to that folder, or override `OUTPUT_DIR` directly. Set `CHECKPOINT_PATH` only if using a custom-trained model (the bundled model is the default).
