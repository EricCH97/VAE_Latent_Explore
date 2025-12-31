import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, MessagePassing

###############################################################################
# 1. Data Loading
###############################################################################
def load_pos(input_path):
    """Load atomic positions and types from LAMMPS dump file."""
    with open(input_path, 'r') as f:
        content = f.read().split('ITEM: TIMESTEP\n')[1:]
    
    positions, atom_types = [], []
    for chunk in content:
        parts = chunk.split('\n')
        n_atoms = int(parts[2].strip())
        pos_start = 8
        pos_data = parts[pos_start:pos_start+n_atoms]
        positions.append(np.array([list(map(float, p.split()[2:5])) for p in pos_data]))
        atom_types.append(np.array([int(p.split()[1]) - 1 for p in pos_data]))
    
    return np.array(positions, dtype=np.float32), np.array(atom_types)

def open_energy(file_path):
    """Load energy values from file."""
    with open(file_path, 'r') as f:
        return np.array([float(line.split()[-1]) for line in f])

###############################################################################
# 2. Graph Construction
###############################################################################
def build_graph(types: Tensor, positions: Tensor, box: Tensor) -> Data:
    """
    Construct a PyG Data object:
      - node features: one-hot encoded atom types
      - edges: computed from periodic displacements (dx, dy, dz, distance)
    """
    n_nodes = positions.size(0)
    disp = positions.unsqueeze(1) - positions.unsqueeze(0)
    
    # Apply periodic boundary conditions
    box_tensor = box.unsqueeze(0).unsqueeze(0)
    disp = torch.remainder(disp + box_tensor/2, box_tensor) - box_tensor/2
    
    # Compute distances and ignore self-edges
    distances = torch.norm(disp, dim=-1)
    distances.fill_diagonal_(float('inf'))
    
    edge_mask = distances < CUTOFF
    senders, receivers = torch.nonzero(edge_mask, as_tuple=True)
    
    num_types = int(types.max()) + 1
    node_features = F.one_hot(types.long(), num_classes=num_types).float()
    
    # Concatenate displacement and distance information for edge attributes
    edge_attr = torch.cat([
        disp[senders, receivers],
        distances[senders, receivers].unsqueeze(-1)
    ], dim=-1)
    
    data = Data(
        x=node_features,
        edge_index=torch.stack([senders, receivers]),
        edge_attr=edge_attr
    )
    return data

def create_graph_data(pos, energy, types, box):
    """
    Build a PyG Data object for one sample.
      - y: energy (scaled)
      - node_target: true atom type (as integer labels)
      - edge_target: ground-truth edge attributes (including distance)
      - pos_true: original 3D positions for RDF loss
    """
    graph = build_graph(types, pos, box)
    graph.y = torch.tensor([energy], dtype=torch.float32)
    graph.node_target = torch.argmax(graph.x, dim=1)
    graph.edge_target = graph.edge_attr.clone()
    graph.pos_true = pos  # store true positions for later RDF loss computation
    return graph

###############################################################################
# 3. Dataset
###############################################################################
class GlassDataset(Dataset):
    """
    Holds a list of pre-built PyG Data objects.
    """
    def __init__(self, data_list):
        super().__init__()
        self.graphs = [create_graph_data(pos, energy, types, box)
                       for pos, energy, types, box in data_list]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]