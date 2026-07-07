import os

_ROOT = os.path.dirname(os.path.abspath(__file__))

# ── Optional helper: scripts/generate_GQD_structures.py ──────────────────────
N      = 4               # number of benzene rings
OUTDIR = 'GQD_structures'  # output directory for generated structures

# ── Adsorption prediction pipeline ────────────────────────────────────────────
# Relative or absolute path to the structure file (any ASE-supported format,
# e.g. POSCAR/CONTCAR, CIF, XYZ). The filename stem is used as the system ID
# in all output filenames — use a descriptive name such as 'GQD_structures/pah_4_0.CONTCAR'.
STRUCTURE_FILE  = 'GQD_structures/pah_4_0.CONTCAR'

# Metal JSON file — choose from the bundled files in metals/.
METAL_JSON      = os.path.join(_ROOT, 'metals', 'Pd.json')   # Pd | Pt | Rh | Ir

# Trained model checkpoint.
CHECKPOINT_PATH = os.path.join(_ROOT, 'GQD-AdsNet_model.pth')

# ── Derived output paths (auto-computed — override OUTPUT_DIR here if needed) ─
# All pipeline outputs are written under OUTPUT_DIR, named <sid>_<metal>
# (e.g. pah_4_0_Pd/), so consecutive runs on different structures or metals
# never overwrite each other.
_sid            = os.path.splitext(os.path.basename(STRUCTURE_FILE or ''))[0] or None
_metal          = os.path.splitext(os.path.basename(METAL_JSON))[0]
OUTPUT_DIR      = f'{_sid}_{_metal}'           if _sid else None
GRAPHS_DIR      = os.path.join(OUTPUT_DIR, 'graphs')           if OUTPUT_DIR else None
PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, 'predictions.csv')  if OUTPUT_DIR else None
ENERGY_MAPS_DIR = os.path.join(OUTPUT_DIR, 'energy_maps')      if OUTPUT_DIR else None
