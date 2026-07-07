# Copy this file to the project root as config.py.
#
# Workflow: start from a structure file (POSCAR/CONTCAR, CIF, XYZ, …)
#   Step 1 — python generate_all_ads_sites.py   → GQD_structures/pah_4_0_Pd/graphs/*.pt
#   Step 2 — python predict_energies.py         → GQD_structures/pah_4_0_Pd/predictions.csv
#   Step 3 — python plot_map_eads.py            → GQD_structures/pah_4_0_Pd/energy_maps/
#
# Set STRUCTURE_FILE to the path of your structure file, then set METAL_JSON
# to the desired metal. All output paths are derived automatically.

import os

_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Optional helper: scripts/generate_GQD_structures.py ──────────────────────
N      = 4                # number of benzene rings
OUTDIR = 'GQD_structures' # output directory for generated structures

# ── Adsorption prediction pipeline ────────────────────────────────────────────
# Relative or absolute path to the structure file (any ASE-supported format).
# The filename stem is used as the system ID in all output filenames.
STRUCTURE_FILE  = 'GQD_structures/pah_4_0.CONTCAR'

# Metal JSON file — choose from the bundled files in metals/.
METAL_JSON      = os.path.join(_ROOT, 'metals', 'Pd.json')   # Pd | Pt | Rh | Ir

# Trained model checkpoint.
CHECKPOINT_PATH = os.path.join(_ROOT, 'GQD-AdsNet_model.pth')

# ── Derived output paths (auto-computed) ──────────────────────────────────────
_sid            = os.path.splitext(os.path.basename(STRUCTURE_FILE or ''))[0] or None
_metal          = os.path.splitext(os.path.basename(METAL_JSON))[0]
OUTPUT_DIR      = f'{_sid}_{_metal}'                           if _sid else None
GRAPHS_DIR      = os.path.join(OUTPUT_DIR, 'graphs')           if OUTPUT_DIR else None
PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, 'predictions.csv')  if OUTPUT_DIR else None
ENERGY_MAPS_DIR = os.path.join(OUTPUT_DIR, 'energy_maps')      if OUTPUT_DIR else None
