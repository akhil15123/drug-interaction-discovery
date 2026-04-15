"""
Molecular Graph Encoder using Graph Isomorphism Network (GIN).
Encodes a drug's molecular graph into a fixed-size embedding vector.

Reference: Xu et al., "How Powerful are Graph Neural Networks?" (ICLR 2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.data import Batch

from src.utils.mol_utils import atom_feature_dim, bond_feature_dim


class GINLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, dropout: float = 0.1):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim * 2),
            nn.BatchNorm1d(out_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )
        self.conv = GINEConv(mlp, edge_dim=edge_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x, edge_index, edge_attr):
        return self.norm(self.conv(x, edge_index, edge_attr))


class MolecularEncoder(nn.Module):
    """
    Encodes a molecular graph into an embedding of size `hidden_dim`.

    Uses multiple GIN layers with residual connections and multi-scale pooling
    (sum + mean + max) for a rich graph-level representation.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        atom_dim = atom_feature_dim()
        bond_dim = bond_feature_dim()

        # Project atom features to hidden dim
        self.atom_proj = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.ReLU(),
        )

        # Project bond features to hidden dim (required by GINEConv)
        self.bond_proj = nn.Linear(bond_dim, hidden_dim)

        self.layers = nn.ModuleList([
            GINLayer(hidden_dim, hidden_dim, edge_dim=hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Multi-scale pooling: concat sum + mean + max
        self.pool_proj = nn.Linear(hidden_dim * 3, hidden_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.atom_proj(x)
        edge_attr = self.bond_proj(edge_attr)

        node_embeddings = [x]
        for layer in self.layers:
            h = layer(x, edge_index, edge_attr)
            x = h + x  # residual connection
            node_embeddings.append(x)

        # Use final layer's node embeddings for pooling
        x_sum = global_add_pool(x, batch)
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)

        graph_emb = torch.cat([x_sum, x_mean, x_max], dim=-1)
        return self.pool_proj(graph_emb)  # [batch_size, hidden_dim]


class DDIPredictor(nn.Module):
    """
    Full Drug-Drug Interaction prediction model.

    Takes two molecular graphs, encodes each with the shared MolecularEncoder,
    then predicts interaction probability and type via a classifier head.

    Architecture:
        Drug A → GIN Encoder ─┐
                               ├─ [h_a | h_b | h_a⊙h_b | |h_a-h_b|] → MLP → logits
        Drug B → GIN Encoder ─┘
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 5,
        num_interaction_types: int = 5,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.encoder = MolecularEncoder(hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout)

        # 4 * hidden_dim because we concat [h_a, h_b, h_a*h_b, |h_a-h_b|]
        fusion_dim = hidden_dim * 4

        self.interaction_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),  # binary: interaction yes/no
        )

        self.type_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_interaction_types),
        )

    def encode_pair(self, batch_a, batch_b):
        h_a = self.encoder(
            batch_a.x, batch_a.edge_index, batch_a.edge_attr, batch_a.batch
        )
        h_b = self.encoder(
            batch_b.x, batch_b.edge_index, batch_b.edge_attr, batch_b.batch
        )
        return h_a, h_b

    def fuse(self, h_a, h_b):
        return torch.cat([h_a, h_b, h_a * h_b, (h_a - h_b).abs()], dim=-1)

    def forward(self, batch_a, batch_b):
        h_a, h_b = self.encode_pair(batch_a, batch_b)
        fused = self.fuse(h_a, h_b)

        interaction_logit = self.interaction_head(fused)       # [B, 1]
        type_logits = self.type_head(fused)                    # [B, num_types]

        return {
            "interaction_prob": torch.sigmoid(interaction_logit).squeeze(-1),
            "interaction_logit": interaction_logit.squeeze(-1),
            "type_logits": type_logits,
            "h_a": h_a,
            "h_b": h_b,
        }
