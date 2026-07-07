import os
from torch_geometric.loader import DataLoader
from collections import defaultdict
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from GraphDataset import GraphDataset
from gnn import GCNRegressor
from train_validate import train, validate
from evaluate import evaluate, evaluate_test, parity_by_metal
from plots import plot_losses


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#seed 
seed = 18  # Use seed = 18 to reproduce the results reported.
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

#dataset
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data')
dataset = GraphDataset(root_dir=_DATA_DIR)

#clean dataset

clean_dataset = [
    g for g in dataset
    if not torch.isnan(g.x).any()
    and not torch.isinf(g.x).any()
    and g.x.shape[1] == 7
]

#split by metal 
metal_groups = defaultdict(list)

for i, data in enumerate(clean_dataset):
    metal_groups[data.metal].append(i)
train_idx, val_idx, test_idx = [], [], []
for metal, indices in metal_groups.items():
    random.shuffle(indices)
    n = len(indices)
    n_train = int(0.70 * n)
    n_val   = int(0.20 * n)
    train_idx += indices[:n_train]
    val_idx   += indices[n_train:n_train + n_val]
    test_idx  += indices[n_train + n_val:]

#split
train_dataset = [clean_dataset[i] for i in train_idx]
val_dataset   = [clean_dataset[i] for i in val_idx]
test_dataset  = [clean_dataset[i] for i in test_idx]


print(f"Train graphs: {len(train_dataset)}")
print(f"Val graphs:   {len(val_dataset)}")
print(f"Test graphs:  {len(test_dataset)}")

#normalization

features_to_normalize = [0, 1, 4, 5, 6]
all_train_features = torch.cat(
    [data.x[:, features_to_normalize] for data in train_dataset],
    dim=0
)

mean = all_train_features.mean(dim=0)
std  = all_train_features.std(dim=0)
std[std == 0] = 1e-8

def normalize_dataset(dataset_split):
    for data in dataset_split:
       data.x[:, features_to_normalize] = (
            data.x[:, features_to_normalize] - mean
        ) / std

normalize_dataset(train_dataset)
normalize_dataset(val_dataset)
normalize_dataset(test_dataset)

#dataloaders

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

#model

model = GCNRegressor(in_channels=7, hidden_channels=64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.MSELoss()

#training

epochs = 500
patience = 100
train_losses = []
val_losses   = []
best_val_loss = float('inf')
patience_counter = 0
best_model_state = None
for epoch in range(epochs):
    avg_train_loss = train(
        model,
        train_loader,
        optimizer,
        loss_fn,
        device
    )


    avg_val_loss = validate(
        model,
        val_loader,
        loss_fn,
        device
    )


    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)

    print(
        f"Epoch {epoch+1:03d} | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Val Loss: {avg_val_loss:.4f}"
    )

    #best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0

        #deepcopy

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

    else:
        patience_counter += 1

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break


if best_model_state is not None:

    model.load_state_dict(best_model_state)

plot_losses(train_losses, val_losses)

print("\nEvaluation on train set:")
preds_train, targets_train, metals_train, metrics_train = evaluate(model, train_loader, device)
 
print("\nEvaluation on validation set:")
preds_val, targets_val, metals_val, metrics_val = evaluate(model, val_loader, device)
 
print("\nEvaluation on test set:")
preds_test, targets_test, metals_test, metrics_test = evaluate_test(
    model,
    test_loader,
    device
)

#Plots by metal
parity_by_metal(preds_train, targets_train, metals_train)
parity_by_metal(preds_val, targets_val, metals_val)
parity_by_metal(preds_test, targets_test, metals_test)



mae_test = metrics_test["mae"]
rmse_test = metrics_test["rmse"]

errors = preds_test.numpy() - targets_test.numpy()

plt.figure(figsize=(6,5))
plt.hist(errors, bins=30)
plt.axvline(0, linestyle=':', color="red")
plt.axvline(np.mean(errors), linestyle='--')
plt.xlabel(r"$E_{GNN} - E_{DFT}$ (eV)", fontsize=18)
plt.ylabel("Frequency", fontsize=18)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
#plt.title("Prediction Error Distribution")
plt.text(
    0.03, 0.95,
    f"MAE = {mae_test:.3f} eV\nRMSE = {rmse_test:.3f} eV", fontsize=13,
    transform=plt.gca().transAxes,
    verticalalignment='top'
)
plt.tight_layout()
plt.savefig("error_distribution.pdf", bbox_inches='tight')
plt.show()


#final metrics
print("FINAL TEST METRICS")
print(f"MAE  = {metrics_test['mae']:.4f}")
print(f"RMSE = {metrics_test['rmse']:.4f}")
print(f"R²   = {metrics_test['r2']:.4f}")

#save best model
torch.save({
    "model_state": best_model_state,
    "mean": mean,
    "std": std,
    "features": features_to_normalize,
    "seed": seed,
}, "GQD-AdsNet_model.pth")

