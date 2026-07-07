# Copy this file to the project root as config.py.
#
# Workflow: start from existing .pt graph files (skip Step 1)
#   Step 2 — python predict_energies.py   → results_Pd/predictions.csv
#   Step 3 — python plot_map_eads.py      → results_Pd/energy_maps/
#
# Set GRAPHS_DIR to the directory containing your .pt files and OUTPUT_DIR
# to the desired output location. Paths are set explicitly (no auto-derivation).

import os

_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Optional helper: scripts/generate_GQD_structures.py ──────────────────────
N      = 4
OUTDIR = 'GQD_structures'

# ── Adsorption prediction pipeline ────────────────────────────────────────────
STRUCTURE_FILE  = None   # not used in this workflow — graphs already exist

METAL_JSON      = os.path.join(_ROOT, 'metals', 'Pd.json')   # Pd | Pt | Rh | Ir
CHECKPOINT_PATH = os.path.join(_ROOT, 'GQD-AdsNet_model.pth')

# ── Explicit output paths ──────────────────────────────────────────────────────
GRAPHS_DIR      = 'path/to/your/graphs'   # directory containing .pt files
OUTPUT_DIR      = 'results_Pd'
PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, 'predictions.csv')
ENERGY_MAPS_DIR = os.path.join(OUTPUT_DIR, 'energy_maps')
