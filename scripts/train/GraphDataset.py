import os
import torch
from torch_geometric.data import Dataset

class GraphDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.files = sorted([
            f for f in os.listdir(root_dir)
            if f.endswith(".pt")
        ])

        self.transform = transform
        self.possible_metals = ["Pd", "Pt", "Rh", "Ir"]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_name = self.files[idx]
        file_path = os.path.join(self.root_dir, file_name)
        data = torch.load(
            file_path,
            map_location="cpu",
            weights_only=False
        )

        #save filename
        data.filename = file_name

        #detect metal in the filename
        parts = file_name.replace(".pt", "").split("_")

        metal = next(
            (p for p in parts if p in self.possible_metals),
            "Unknown"
        )

        data.metal = metal

        #transform
        if self.transform:
            data = self.transform(data)

        return data
