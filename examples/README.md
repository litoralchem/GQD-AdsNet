# Config examples

These are ready-to-use `config.py` templates for the three entry-point workflows. Copy the relevant file to the project root as `config.py` and edit the paths before running.

| File | Starting point | Steps to run |
|------|----------------|--------------|
| `config_from_structure_file.py` | A structure file (POSCAR/CONTCAR, CIF, XYZ, …) | Steps 1 → 2 → 3 |
| `config_from_pt_files.py` | Existing `.pt` graph files | Steps 2 → 3 |
| `config_retrain.py` | Retrain the model first, then predict | Step 0 (train), then 1 → 2 → 3 |

See [`docs/USAGE.md`](../docs/USAGE.md) for a full description of each step.
