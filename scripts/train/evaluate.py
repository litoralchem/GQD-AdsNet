import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def parity_by_metal(preds, targets, metals):

    preds = preds.numpy()
    targets = targets.numpy()

    unique_metals = sorted(list(set(metals)))

    fig, axes = plt.subplots(2, 2, figsize=(10,10))
    axes = axes.flatten()

    color_map = {
        "Pd": "tab:cyan",
        "Pt": "gray",
        "Rh": "olive",
        "Ir": "orange"
    }

    global_min = min(targets.min(), preds.min())
    global_max = max(targets.max(), preds.max())

    for ax, metal in zip(axes, unique_metals):

        idx = [i for i, m in enumerate(metals) if m == metal]

        if len(idx) == 0:
            continue

        pred_m = preds[idx]
        target_m = targets[idx]

        #metrics
        mae = np.mean(np.abs(target_m - pred_m))
        rmse = np.sqrt(mean_squared_error(target_m, pred_m))
        r2 = r2_score(target_m, pred_m)

        #scatter
        ax.scatter(
            target_m,
            pred_m,
            alpha=1,
            s=100,
            c=color_map.get(metal, "gray"),
            edgecolors='black',
            linewidths=0.3
        )

        #parity line
        ax.plot(
            [global_min, global_max],
            [global_min, global_max],
            linestyle='--',
            linewidth=1.5,
            color="red"
        )

        ax.set_xlim(global_min, global_max)
        ax.set_ylim(global_min, global_max)
        ax.set_aspect('equal')

        ax.set_title(f"{metal}", fontsize=30)
        ax.set_xlabel(r"$E_{DFT}$ (eV)", fontsize=30)
        ax.set_ylabel(r"$E_{GNN}$ (eV)", fontsize=30)

        ax.tick_params(axis='both', labelsize=14)

        ax.text(
            0.05,
            0.95,
            f"MAE = {mae:.3f} eV\n$R^2$ = {r2:.3f}",
            transform=ax.transAxes,
            verticalalignment='top',
            fontsize=20
        )

    plt.tight_layout()

    plt.savefig("parity_by_metal.pdf", bbox_inches='tight')
    plt.savefig("parity_by_metal.png", dpi=300, bbox_inches='tight')
    plt.show()


def evaluate_test(model, loader, device):
    model.eval()
    preds, targets, metals = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.batch)
            preds.append(pred.cpu())
            targets.append(batch.y.cpu())
            metals.extend(batch.metal) 

    preds = torch.cat(preds)
    targets = torch.cat(targets)

    nan_mask = torch.isnan(preds) | torch.isnan(targets)
    preds, targets = preds[~nan_mask], targets[~nan_mask]
    metals = [m for i, m in enumerate(metals) if not nan_mask[i]]

    if len(preds) == 0:
        print("\n Test evaluation skipped: No valid samples after removing NaNs.")
        return None, None, None, None

    test_mse = F.mse_loss(preds, targets).item()
    r2 = r2_score(targets, preds)
    test_mae = mean_absolute_error(targets, preds)

    color_map = {"Pd": "tab:cyan", "Pt": "gray", "Rh": "olive", "Ir": "orange"}
    colors = [color_map.get(m, "gray") for m in metals]

    plt.figure(figsize=(5, 5))
    plt.scatter(targets, preds, alpha=0.9, c="black")
    plt.plot([-3, -0.5], [-3, -0.5], color='firebrick', linestyle='--')
    plt.xlabel('$E_{DFT}$ (eV)', size=18)
    plt.ylabel('$E_{GNN}$ (eV)', size=18)
    xmin, xmax = plt.xlim(-3,-0.5)
    ymin, ymax = plt.ylim(-3,-0.5)
    plt.xticks(np.arange(xmin, xmax + 0.5, 0.5), fontsize=12)
    plt.yticks(np.arange(ymin, ymax + 0.5, 0.5), fontsize=12)
    plt.text(0.05, 0.95, f"MAE = {test_mae:.3f} eV\n$R^2$ = {r2:.3f}",
             transform=plt.gca().transAxes,
             fontsize=14, verticalalignment='top')
    plt.savefig('test.png', bbox_inches='tight')
    plt.show()

    print(f" MSE: {test_mse:.4f}, MAE: {test_mae:.4f} R²: {r2:.3f}")
    metrics = {
        "rmse": np.sqrt(test_mse),
        "mae": test_mae,
        "r2": r2,
    }

    return preds, targets, metals, metrics


def evaluate(model, loader, device):
    model.eval()
    preds = []
    targets = []
    metals = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(
                batch.x,
                batch.edge_index,
                batch.batch
            )

            preds.append(pred.cpu())
            targets.append(batch.y.cpu())
            metals.extend(batch.metal)

    preds = torch.cat(preds)
    targets = torch.cat(targets)

    nan_mask = torch.isnan(preds) | torch.isnan(targets)
    preds = preds[~nan_mask]
    targets = targets[~nan_mask]

    metals = [
        m for i, m in enumerate(metals)
        if not nan_mask[i]
    ]

    if len(preds) == 0:
        print("No valid samples after removing NaNs.")
        return None, None, None, None

    mse = F.mse_loss(preds, targets).item()

    metrics = {
        "rmse": np.sqrt(mse),
        "mae": mean_absolute_error(
            targets.numpy(),
            preds.numpy()
        ),
        "r2": r2_score(
            targets.numpy(),
            preds.numpy()
        )
    }

    return preds, targets, metals, metrics
