from __future__ import print_function, division
import matplotlib.pyplot as plt


def plot_losses(train_losses, val_losses):
    plt.plot(train_losses, label='Training')
    plt.plot(val_losses, label='Validation')
    plt.xlabel("Epochs", fontsize=18)
    plt.ylabel("Loss (MSE)", fontsize=18)
    plt.tick_params(axis='both', labelsize=14)
    plt.legend()
    plt.grid(True)
    plt.savefig('losses.pdf', bbox_inches='tight')
    plt.show()



def parity_plot(preds, targets, metals, metrics, title=""):
    color_map = {
        "Pd": "tab:cyan",
        "Pt": "gray",
        "Rh": "olive",
        "Ir": "orange"
    }

    colors = [
        color_map.get(m, "gray")
        for m in metals
    ]

    plt.figure(figsize=(5,5))
    plt.scatter(    
        targets,
        preds,
        c=colors,
        s=50,
        alpha=0.8,
        linewidths=0.5
    )

    lims = [
        min(targets.min().item(), preds.min().item()),
        max(targets.max().item(), preds.max().item())
    ]

    plt.plot(lims, lims, '--', color='firebrick')
    plt.xlim(lims)
    plt.ylim(lims)
    plt.gca().set_aspect("equal")

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker='o',
            color='w',
            markerfacecolor=c,
            markeredgecolor='black',
            markersize=8,
            label=m
        )
        for m, c in color_map.items()
    ]


    plt.legend(handles=handles)
    plt.xlabel(r"$E_{DFT}$ (eV)")
    plt.ylabel(r"$E_{GNN}$ (eV)")
    plt.title(title)
    plt.text(0.05, 0.95,(
         f"RMSE = {metrics['rmse']:.3f} eV\n"
         f"MAE = {metrics['mae']:.3f} eV\n"
         f"$R^2$ = {metrics['r2']:.3f}"
        ),

        transform=plt.gca().transAxes,
        verticalalignment='top'
    )

    plt.tight_layout()
    plt.show()
