import os
import sys
import torch
import pandas as pd

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'scripts', 'train'))

from torch_geometric.loader import DataLoader
from GraphDataset import GraphDataset
from gnn import GCNRegressor

from config import GRAPHS_DIR, CHECKPOINT_PATH, PREDICTIONS_CSV

if not PREDICTIONS_CSV:
    raise ValueError("STRUCTURE_FILE is not set. Edit config.py at the project root.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(CHECKPOINT_PATH, weights_only=False)
features_to_normalize = checkpoint["features"]
model = GCNRegressor(in_channels=7, hidden_channels=64)
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()
mean = checkpoint["mean"]
std = checkpoint["std"]

dataset = GraphDataset(root_dir=GRAPHS_DIR)
loader = DataLoader(dataset, batch_size=8, shuffle=False)

preds = []
names = []

with torch.no_grad():
    for batch in loader:
        batch = batch.to(device)
        batch.x[:, features_to_normalize] = (
            batch.x[:, features_to_normalize] - mean
        ) / std
        pred = model(batch.x, batch.edge_index, batch.batch)
        preds.append(pred.cpu())

        if hasattr(batch, "filename"):
            names.extend(batch.filename)

preds = torch.cat(preds)
for i in range(len(preds)):
    print(f"{names[i]} → Eads = {preds[i].item():.4f} eV")


df = pd.DataFrame({
    "file": names,
    "Eads_pred": preds.numpy()
})

os.makedirs(os.path.dirname(PREDICTIONS_CSV), exist_ok=True)
df.to_csv(PREDICTIONS_CSV, index=False)

