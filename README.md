# GQD-AdsNet

**Graph Neural Networks Unlock Rapid Exploration of Transition Metal Adsorption on Graphene Quantum Dots**


![Conceptual Figure](figures/conceptual_figure.svg)

---

## Overview

GQD-AdsNet is a Graph Neural Network (GNN) framework for predicting transition metal adsorption energies on graphene quantum dots (GQDs). It bypasses the computational cost of Density Functional Theory (DFT) calculations while maintaining chemical accuracy, achieving a speedup of ~10⁶× at inference time.

The model is trained on DFT-calculated adsorption energies for four transition metals — **Pd, Pt, Rh, Ir** — on all high-symmetry adsorption sites (top, bridge and hollow) of six graphene quantum dots (GQDs)


---

## Model Architecture

![Network Architecture](figures/architecture.svg)

The model uses graph representations as input, where each node corresponds to an atom and is characterized by seven node features: atomic number, electron affinity, internal/external site indicator, hydrogen-connectivity indicator, group, period, and a distance-based feature.

| Feature | Description | Values / Calculation |
|---------|-------------|----------------------|
| log(Z) | Logarithm of the atomic number | log(Z) |
| Electron affinity | Electron affinity | eV |
| Internal/external site indicator | Indicates whether the atom belongs to an interior or external position within the GQD | 0 = internal, 1 = edge |
| Hydrogen-connectivity indicator | Indicates whether the atom is bonded to a hydrogen atom | 0 = no H connection, 1 = H connection |
| Group | Periodic table group | Integer value |
| Period | Periodic table period | Integer value |
| Distance to adsorbed metal atom | Measure of the spatial proximity between the node and the adsorbed metal atom | 1 / (1 + [(x_vi - x_M)² + (y_vi - y_M)² + (z_vi - z_M)²]) |

---

## Quick Start

For users comfortable with Python/PyTorch environments — full details in [docs/INSTALL.md](docs/INSTALL.md) and [docs/USAGE.md](docs/USAGE.md). For a complete visual reference including architecture diagrams and implementation notes, see [docs/MANUAL.html](docs/MANUAL.html).

**Install**

```bash
git clone https://github.com/lgoncebat/GQD-AdsNet.git
cd GQD-AdsNet
pip install torch torch-geometric ase numpy pandas plotly
```

**Predict adsorption energies from a structure file**

```bash
cp examples/config_from_structure_file.py config.py
# edit config.py: set STRUCTURE_FILE (POSCAR/CONTCAR, CIF, XYZ, ...) and METAL_JSON
```

> **Don't have a structure file yet?** The example `config.py` points to `GQD_structures/pah_4_0.CONTCAR`, a sample structure that does **not** exist until you generate it. Run the helper script first (produces 7 sample GQDs in `GQD_structures/`):
> ```bash
> python scripts/generate_GQD_structures.py
> ```
> If you already have your own structure file, skip this and point `STRUCTURE_FILE` at it instead.

```bash
python generate_all_ads_sites.py   # generate adsorption site graphs
python predict_energies.py         # predict adsorption energies
```

Results are written to `<sid>_<metal>/predictions.csv`. See [docs/USAGE.md](docs/USAGE.md) for training the model from scratch, running on existing `.pt` graphs, and generating adsorption energy maps.

---

## Results

| Metric | Value |
|--------|-------|
| R²     | 0.906 |
| RMSE   | 0.134 eV |
| MAE    | 0.101 eV |

---

## Repository Structure

```
GQD-AdsNet/
├── config.py                     # User configuration — edit before running (all variables)
├── generate_all_ads_sites.py     # Generates .pt graphs for all adsorption sites
├── predict_energies.py           # Predicts adsorption energies using the GNN model
├── plot_map_eads.py              # Generates an adsorption energy map
├── GQD-AdsNet_model.pth          # Trained model checkpoint
├── metals/                       # Metal property files (Z, AE, group, period, z_offset)
│   ├── Pd.json
│   ├── Pt.json
│   ├── Rh.json
│   └── Ir.json
├── scripts/                      # Optional helper scripts (not required for prediction)
│   ├── generate_GQD_structures.py  # Generates GQD structures (POSCAR/CONTCAR)
│   └── train/                    # Retrains the GNN model from scratch
│       ├── GraphDataset.py
│       ├── gnn.py
│       ├── train_validate.py
│       ├── evaluate.py
│       ├── plots.py
│       └── main.py
├── data/                         # PyG graph files (.pt)
├── figures/                      # Figures for README
│   ├── conceptual_figure.svg
│   └── architecture.svg
├── docs/                         # Documentation
│   ├── INSTALL.md
│   ├── USAGE.md
│   └── MANUAL.html               # Full visual manual with diagrams and implementation notes
├── examples/                     # Ready-to-use config.py templates for each workflow
│   ├── config_from_structure_file.py
│   ├── config_from_pt_files.py
│   └── config_retrain.py
├── LICENSE
└── README.md
```

---

## Citation

This work is currently under review. Citation information will be added upon publication.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
