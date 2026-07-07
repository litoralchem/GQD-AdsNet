import os
import sys
import torch
import matplotlib.pyplot as plt
import pandas as pd

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)

from config import GRAPHS_DIR, PREDICTIONS_CSV, ENERGY_MAPS_DIR

if not ENERGY_MAPS_DIR:
    raise ValueError("STRUCTURE_FILE is not set. Edit config.py at the project root.")

os.makedirs(ENERGY_MAPS_DIR, exist_ok=True)

pred = pd.read_csv(PREDICTIONS_CSV)
pred["ID"] = pred["file"].str.replace(".pt", "", regex=False)
rows = []
for fname in os.listdir(GRAPHS_DIR):
    if fname.endswith(".pt"):
        data = torch.load(os.path.join(GRAPHS_DIR, fname), weights_only=False)
        ID = fname.replace(".pt", "")
        match = pred[pred["ID"] == ID]
        if match.empty:
            continue
        Eads_pred = float(match["Eads_pred"].values[0])
        x = float(data.pos[0][0])
        y = float(data.pos[0][1])
        rows.append({
            "x": x,
            "y": y,
            "site_type": data.site_type,
            "Eads_pred": Eads_pred
        })
df = pd.DataFrame(rows)
plt.figure()
sc = plt.scatter(df["x"], df["y"], c=df["Eads_pred"])
plt.colorbar(sc, label="$E_{GNN}$ (eV)")
plt.xticks([])
plt.yticks([])
plt.axis("equal")
plt.title("Adsorption energy map")
plt.savefig(os.path.join(ENERGY_MAPS_DIR, 'energy_map.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(ENERGY_MAPS_DIR, 'energy_map.png'))
plt.show()
