# Copy this file to the project root as config.py.
#
# Workflow: retrain the model, then predict with the new checkpoint.
#
# Step 0 — retrain (no config needed):
#   python scripts/train/main.py
#   → saves GQD-AdsNet_model.pth to the current working directory (project root)
#   → also writes losses.pdf, parity_by_metal.pdf, test.png, error_distribution.pdf
#
# Then run the prediction pipeline as usual (Steps 1–3):
#   python generate_all_ads_sites.py
#   python predict_energies.py
#   python plot_map_eads.py
#
# If you saved the model under a different name, update CHECKPOINT_PATH below.

import os

_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Optional helper: scripts/generate_GQD_structures.py ──────────────────────
N      = 4
OUTDIR = 'GQD_structures'

# ── Adsorption prediction pipeline ────────────────────────────────────────────
STRUCTURE_FILE  = 'GQD_structures/pah_4_0.CONTCAR'
METAL_JSON      = os.path.join(_ROOT, 'metals', 'Pd.json')   # Pd | Pt | Rh | Ir

# Point to your retrained model (default: GQD-AdsNet_model.pth in project root).
CHECKPOINT_PATH = os.path.join(_ROOT, 'GQD-AdsNet_model.pth')

# ── Derived output paths (auto-computed) ──────────────────────────────────────
_sid            = os.path.splitext(os.path.basename(STRUCTURE_FILE or ''))[0] or None
_metal          = os.path.splitext(os.path.basename(METAL_JSON))[0]
OUTPUT_DIR      = f'{_sid}_{_metal}'                           if _sid else None
GRAPHS_DIR      = os.path.join(OUTPUT_DIR, 'graphs')           if OUTPUT_DIR else None
PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, 'predictions.csv')  if OUTPUT_DIR else None
ENERGY_MAPS_DIR = os.path.join(OUTPUT_DIR, 'energy_maps')      if OUTPUT_DIR else None
