"""
process_sites(
    structure_file = STRUCTURE_FILE,
    metal_json   = METAL_JSON,
    save_dir     = GRAPHS_DIR,
)

Metal JSON format (Pd.json):
{
    "symbol":   "Pd",
    "Z":        46,
    "AE":       0.5596,
    "group":    10,
    "period":   5,
    "z_offset": 2.0
}
  z_offset: height of the metal above the graphene plane in angstroms (default: 2.0)
"""
import builtins
import os
import sys
import json
import itertools
import numpy as np
import pandas as pd
import torch
import traceback
from math import log
from ase.io import read
from torch_geometric.data import Data
from torch.serialization import add_safe_globals

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)
from config import STRUCTURE_FILE, METAL_JSON, GRAPHS_DIR

# Compute neighbors from structure
def get_neighbors(i, atoms):
    neigh_C, neigh_H = [], []

    for j, a in enumerate(atoms):
        if i == j:
            continue

        pair = tuple(sorted([atoms[i].symbol, a.symbol]))
        if pair not in BOND_THRESHOLDS:
            continue

        dist = np.linalg.norm(atoms[i].position - a.position)
        if dist < BOND_THRESHOLDS[pair]:
            if a.symbol == 'C':
                neigh_C.append(j)
            elif a.symbol == 'H':
                neigh_H.append(j)

    return neigh_C, neigh_H


def compute_carbon_features(structure):
    n = len(structure)

    carbon_neighbors = [[] for _ in structure]
    nH = [0] * n

    for i, atom in enumerate(structure):
        if atom.symbol != 'C':
            continue

        neigh_C, neigh_H = get_neighbors(i, structure)
        carbon_neighbors[i] = neigh_C
        nH[i] = len(neigh_H)

    internal_border = [0.0] * n
    bonded_to_H = [0.0] * n

    # Step 1: base border
    border = [False] * n
    for i, atom in enumerate(structure):
        if atom.symbol != 'C':
            continue

        if len(carbon_neighbors[i]) < 3 or nH[i] > 0:
            border[i] = True

    # Step 2: expand border
    expanded_border = border.copy()
    for i, atom in enumerate(structure):
        if atom.symbol != 'C':
            continue

        if not border[i]:
            if any(border[j] for j in carbon_neighbors[i]):
                expanded_border[i] = True

    # Step 3: final features
    for i, atom in enumerate(structure):
        if atom.symbol != 'C':
            continue

        bonded_to_H[i] = 1.0 if nH[i] > 0 else 0.0
        internal_border[i] = 1.0 if expanded_border[i] else 0.0

    return internal_border, bonded_to_H


add_safe_globals([Data])

# Constants
BOND_THRESHOLDS = {
    ('C', 'C'):  1.55,
    ('C', 'O'):  1.43,
    ('C', 'N'):  1.47,
    ('C', 'H'):  1.15,
    ('C', 'Pd'): 2.65,
    ('C', 'Rh'): 2.65,
    ('C', 'Pt'): 2.65,
    ('C', 'Ir'): 2.65,
}
CC_BOND_MAX = 1.55
METAL_SYMS  = {'Pd', 'Rh', 'Pt', 'Ir'}


# 1. SITE DETECTION

def find_cc_bonds(atoms):
    carbons = [(i, a) for i, a in enumerate(atoms) if a.symbol == 'C']
    bonds = []
    for (i, ai), (j, aj) in itertools.combinations(carbons, 2):
        if np.linalg.norm(ai.position - aj.position) < CC_BOND_MAX:
            bonds.append((i, j))
    return bonds


def find_rings(atoms, bonds):
    """Detects 6-carbon rings."""
    from collections import defaultdict
    carbon_idx = {i for i, a in enumerate(atoms) if a.symbol == 'C'}
    adj = defaultdict(set)
    for i, j in bonds:
        if i in carbon_idx and j in carbon_idx:
            adj[i].add(j); adj[j].add(i)

    rings = set()

    def dfs(start, curr, path, depth):
        if depth == 6:
            if start in adj[curr]:
                rings.add(tuple(sorted(path)))
            return
        for nb in adj[curr]:
            if nb not in path:
                dfs(start, nb, path + [nb], depth + 1)

    for node in carbon_idx:
        dfs(node, node, [node], 1)
    return [list(r) for r in rings]


def compute_sites(atoms):
    """
    Computes top/bridge/hollow adsorption sites from an ASE atom list.
    Returns a list of dicts with 'type', 'pos', 'label'.
    """
    bonds = find_cc_bonds(atoms)
    rings = find_rings(atoms, bonds)
    z_ref = np.mean([a.position[2] for a in atoms if a.symbol == 'C'])

    sites = []

    for i, a in enumerate(atoms):
        if a.symbol == 'C':
            sites.append({
                'type':      'top',
                'pos':       a.position.copy(),
                'label':     f'top_C{i}',
                'ref_atoms': [i],
            })

    for i, j in bonds:
        mid = (atoms[i].position + atoms[j].position) / 2
        sites.append({
            'type':      'bridge',
            'pos':       mid,
            'label':     f'bridge_{i}_{j}',
            'ref_atoms': [i, j],
        })

    for ring in rings:
        centroid = np.mean([atoms[k].position for k in ring], axis=0)
        sites.append({
            'type':      'hollow',
            'pos':       centroid,
            'label':     f'hollow_{"_".join(map(str, sorted(ring)))}',
            'ref_atoms': list(ring),
        })

    print(f"  Sites: {sum(1 for s in sites if s['type']=='top')} top | "
          f"{sum(1 for s in sites if s['type']=='bridge')} bridge | "
          f"{sum(1 for s in sites if s['type']=='hollow')} hollow")
    return sites, z_ref


# 2. GRAPH CONSTRUCTION

def metal_atom_type(site, internal_border):
    """
    Computes the atom_type of the metal based on the adsorption site.
      top    -> atom_type of the C below
      bridge -> 1 only if BOTH carbons are border atoms, 0 if any is internal
      hollow -> 0 always (all internal by definition)
    """
    ref = site['ref_atoms']
    if site['type'] == 'top':
        return float(internal_border[ref[0]])
    elif site['type'] == 'bridge':
        return float(builtins.all(internal_border[i] == 1.0 for i in ref))
    else:  # hollow
        return 0.0


def build_and_convert(atoms_graphene, internal_border, bonded_to_H, metal_data, metal_pos, site):
    """
    Builds the graph and returns a PyG Data object.

    atoms_graphene : list of ASE atoms (no H, no metal)
    internal_border: border/internal feature per atom
    bonded_to_H    : H-bonding feature per atom
    metal_data     : dict with keys Z, AE, group, period, symbol
    metal_pos      : np.array [x, y, z] metal position
    site           : site dict (includes type and ref_atoms)
    """
    N_graphene = len(atoms_graphene)

    # Quantum dot node features
    graphene_attrs = []
    for i, atom in enumerate(atoms_graphene):
        delta = atom.position - metal_pos
        dist  = float(np.dot(delta, delta))
        graphene_attrs.append({
            'symbol':   atom.symbol,
            'position': atom.position.copy(),
            'features': [
                float(log(atom.number)),   # Z from ASE
                1.2644,                    # AE (adjust if needed)
                internal_border[i],
                bonded_to_H[i],
                14.0,                      # C group
                2.0,                       # C period
                1.0 / (1.0 + dist),
            ]
        })

    # Metal node features (node 0)
    metal_features = [
        float(log(float(metal_data['Z']))),
        float(metal_data['AE']),
        metal_atom_type(site, internal_border),  # border or internal based on site
        0.0,   # bonded_to_H: always 0 for metal
        float(metal_data['group']),
        float(metal_data['period']),
        1.0,   # dist_feature: distance to itself = 0 -> 1/(1+0) = 1
    ]

    # Feature matrix: metal first
    all_features = [metal_features] + [a['features'] for a in graphene_attrs]
    x = torch.tensor(all_features, dtype=torch.float)

    # Edges
    edges = []

    # Metal-carbon edges
    metal_sym = metal_data['symbol']
    for i, atom in enumerate(atoms_graphene):
        pair = tuple(sorted([metal_sym, atom.symbol]))
        dist = np.linalg.norm(metal_pos - atom.position)
        if pair in BOND_THRESHOLDS and dist < BOND_THRESHOLDS[pair]:
            edges.append([0, i + 1])
            edges.append([i + 1, 0])

    # Graphene-graphene edges
    for i in range(N_graphene):
        for j in range(i + 1, N_graphene):
            pair = tuple(sorted([atoms_graphene[i].symbol, atoms_graphene[j].symbol]))
            dist = np.linalg.norm(atoms_graphene[i].position - atoms_graphene[j].position)
            if pair in BOND_THRESHOLDS and dist < BOND_THRESHOLDS[pair]:
                edges.append([i + 1, j + 1])
                edges.append([j + 1, i + 1])

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    # Real positions [x, y, z] in angstroms -- metal first
    all_positions = [metal_pos] + [a['position'] for a in graphene_attrs]
    pos = torch.tensor(all_positions, dtype=torch.float)

    # Node symbols (for visualization)
    all_symbols = [metal_data['symbol']] + [a['symbol'] for a in graphene_attrs]

    data = Data(x=x, edge_index=edge_index, pos=pos)
    data.symbols   = all_symbols    # list of strings
    data.site_type = site['type']   # 'top', 'bridge' or 'hollow'

    return data


# 3. MAIN PIPELINE

def process_sites(structure_file, metal_json, save_dir,
                  id_prop_csv=None, system_id=None):
    """
    Generates one .pt file per adsorption site.

    structure_file : path to the structure file (any ASE-supported format) of the quantum dot without metal
    metal_json   : JSON with metal data
    save_dir     : output directory
    id_prop_csv  : CSV with ID,target (optional)
    system_id    : base name for output files (default: stem of structure_file)
    """
    if not structure_file:
        raise ValueError(
            "STRUCTURE_FILE is not set. Edit config.py at the project root "
            "and set it to the path of your structure file "
            "(e.g. 'newGQD/pah_4_0.CONTCAR'). The filename stem is used as "
            "the system ID in all output filenames."
        )

    os.makedirs(save_dir, exist_ok=True)

    # Load metal
    with open(metal_json) as f:
        metal_data = json.load(f)
    print(f"Metal: {metal_data['symbol']}  Z={metal_data['Z']}  "
          f"AE={metal_data['AE']}  group={metal_data['group']}  period={metal_data['period']}")

    z_offset = float(metal_data.get('z_offset', 2.0))

    # Load graphene structure
    structure = read(structure_file)
    internal_border_full, bonded_to_H_full = compute_carbon_features(structure)

    # Filter out H atoms
    non_H_idx      = [i for i, a in enumerate(structure) if a.symbol != 'H']
    atoms_graphene = [structure[i] for i in non_H_idx]
    internal_border = [internal_border_full[i] for i in non_H_idx]
    bonded_to_H     = [bonded_to_H_full[i] for i in non_H_idx]

    # Detect sites
    print("Detecting sites...")
    sites, z_graphene = compute_sites(atoms_graphene)
    z_metal = z_graphene + z_offset
    print(f"  z graphene = {z_graphene:.3f}   z metal = {z_metal:.3f}")

    # Optional target
    sid = system_id or os.path.splitext(os.path.basename(structure_file))[0]
    target_value = None
    if id_prop_csv:
        df  = pd.read_csv(id_prop_csv)
        row = df.loc[df['ID'] == sid]
        if not row.empty:
            target_value = float(str(row.iloc[0, 1]).replace(',', '.'))
            print(f"  Target: {target_value}")

    # Generate graphs
    print(f"\nGenerating graphs...")
    ok = skip = 0
    for site in sites:
        metal_pos = np.array([site['pos'][0], site['pos'][1], z_metal])
        try:
            data = build_and_convert(atoms_graphene, internal_border, bonded_to_H,
                                     metal_data, metal_pos, site)
            if target_value is not None:
                data.y = torch.tensor([target_value], dtype=torch.float)

            fname = f"{sid}_{metal_data['symbol']}_{site['label']}.pt"
            torch.save(data, os.path.join(save_dir, fname))
            ok += 1
        except Exception as e:
            print(f"\n[ERROR in {site['label']}]")
            traceback.print_exc()
            skip += 1

    print(f"\nDone: {ok} graphs saved to '{save_dir}'  ({skip} errors)")


# 4. SITE VISUALIZATION

def visualize_sites(structure_file, metal_json=None):
    """
    Displays the quantum dot with adsorption sites marked.
    Useful for verification before generating graphs.
    """
    import plotly.graph_objects as go

    structure = read(structure_file)
    non_H_idx = [i for i, a in enumerate(structure) if a.symbol != 'H']
    atoms = [structure[i] for i in non_H_idx]

    sites, z_ref = compute_sites(atoms)

    ATOM_COLOR = {'C': '#60a5fa', 'O': '#f87171', 'N': '#34d399'}
    SITE_STYLE = {
        'top':    dict(color='rgba(255,255,255,0.6)', size=8,  symbol='circle-open'),
        'bridge': dict(color='rgba(250,204,21,0.85)', size=10, symbol='diamond'),
        'hollow': dict(color='rgba(52,211,153,0.9)',  size=14, symbol='hexagon'),
    }

    fig = go.Figure()

    # Atoms
    for sym in dict.fromkeys(a.symbol for a in atoms):
        idx = [i for i, a in enumerate(atoms) if a.symbol == sym]
        fig.add_trace(go.Scatter(
            x=[atoms[i].position[0] for i in idx],
            y=[atoms[i].position[1] for i in idx],
            mode='markers+text',
            name=sym,
            text=[sym] * len(idx),
            textposition='middle center',
            textfont=dict(size=8, color='white'),
            marker=dict(size=18, color=ATOM_COLOR.get(sym, '#94a3b8'),
                        line=dict(color='white', width=1)),
        ))

    # Sites
    for stype, style in SITE_STYLE.items():
        sl = [s for s in sites if s['type'] == stype]
        if not sl:
            continue
        fig.add_trace(go.Scatter(
            x=[s['pos'][0] for s in sl],
            y=[s['pos'][1] for s in sl],
            mode='markers',
            name=f'{stype} ({len(sl)})',
            marker=dict(**style, line=dict(color='white', width=1)),
            hovertemplate=f'<b>{stype}</b><br>%{{text}}<extra></extra>',
            text=[s['label'] for s in sl],
        ))

    fig.update_layout(
        title='Adsorption sites',
        xaxis=dict(title='x (Å)', scaleanchor='y', gridcolor='#1e2430'),
        yaxis=dict(title='y (Å)', gridcolor='#1e2430'),
        plot_bgcolor='#111318', paper_bgcolor='#0a0c10',
        font=dict(color='#94a3b8', family='monospace'),
        height=600,
        legend=dict(bgcolor='rgba(17,19,24,0.8)', bordercolor='#2a2f3d', borderwidth=1),
    )
    fig.show()

if __name__ == "__main__":
    process_sites(
        structure_file = STRUCTURE_FILE,
        metal_json   = METAL_JSON,
        save_dir     = GRAPHS_DIR,
    )


