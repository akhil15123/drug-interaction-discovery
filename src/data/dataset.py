"""PyTorch Geometric dataset — converts drug pairs to graph objects for DDI prediction."""

import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.utils import to_undirected
from rdkit import Chem
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from loguru import logger

from src.utils.mol_utils import smiles_to_mol, atom_features, bond_features


class DrugGraph(Data):
    """Single drug as a molecular graph."""

    @classmethod
    def from_smiles(cls, smiles: str, drug_id: str = "") -> Optional["DrugGraph"]:
        mol = smiles_to_mol(smiles)
        if mol is None:
            logger.warning(f"Could not parse SMILES for {drug_id}: {smiles}")
            return None

        # Node features
        x = torch.tensor(
            np.array([atom_features(a) for a in mol.GetAtoms()]),
            dtype=torch.float,
        )

        # Edge index + edge features
        edge_index, edge_attr = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            feat = bond_features(bond)
            edge_index += [[i, j], [j, i]]
            edge_attr += [feat, feat]

        if len(edge_index) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr = torch.zeros((0, 9), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(np.array(edge_attr), dtype=torch.float)

        return cls(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles, drug_id=drug_id)


class DDIDataset(Dataset):
    """
    Drug-Drug Interaction dataset.

    CSV format expected:
        drug_a_smiles, drug_b_smiles, drug_a_id, drug_b_id, label, interaction_type

    label: 1 = interaction exists, 0 = no known interaction
    interaction_type: string category (e.g. 'pharmacokinetic', 'pharmacodynamic')
    """

    INTERACTION_TYPES = [
        "pharmacokinetic",
        "pharmacodynamic",
        "synergistic",
        "antagonistic",
        "unknown",
    ]

    def __init__(self, csv_path: str, root: str = "data/processed", transform=None):
        self.csv_path = Path(csv_path)
        self._df = pd.read_csv(csv_path)
        self._cache: dict[int, tuple] = {}
        super().__init__(root=root, transform=transform)
        logger.info(f"Loaded {len(self._df)} drug pairs from {csv_path}")

    def len(self) -> int:
        return len(self._df)

    def get(self, idx: int) -> Data:
        if idx in self._cache:
            return self._cache[idx]

        row = self._df.iloc[idx]
        graph_a = DrugGraph.from_smiles(row["drug_a_smiles"], row.get("drug_a_id", ""))
        graph_b = DrugGraph.from_smiles(row["drug_b_smiles"], row.get("drug_b_id", ""))

        label = torch.tensor([int(row["label"])], dtype=torch.float)
        interaction_type = row.get("interaction_type", "unknown")
        type_idx = torch.tensor(
            [self.INTERACTION_TYPES.index(interaction_type)
             if interaction_type in self.INTERACTION_TYPES else 4],
            dtype=torch.long,
        )

        # Pack both graphs into a single Data object with _a / _b suffixes
        data = Data(
            x_a=graph_a.x, edge_index_a=graph_a.edge_index, edge_attr_a=graph_a.edge_attr,
            x_b=graph_b.x, edge_index_b=graph_b.edge_index, edge_attr_b=graph_b.edge_attr,
            y=label, interaction_type=type_idx,
            smiles_a=row["drug_a_smiles"], smiles_b=row["drug_b_smiles"],
        )
        self._cache[idx] = data
        return data


def load_sample_data() -> pd.DataFrame:
    """
    Returns a tiny in-memory sample dataset for quick testing.
    Real data: download from DrugBank (https://go.drugbank.com/releases/latest)
    or use DeepDDI / TWOSIDES datasets.
    """
    samples = [
        # Warfarin + Aspirin → known PK interaction (aspirin inhibits warfarin metabolism)
        {
            "drug_a_smiles": "CC(=O)Cc1ccc(cc1)C(C)(C)C",  # simplified warfarin-like
            "drug_b_smiles": "CC(=O)Oc1ccccc1C(=O)O",       # aspirin
            "drug_a_id": "DB00682",
            "drug_b_id": "DB00945",
            "label": 1,
            "interaction_type": "pharmacokinetic",
        },
        # Metformin + Alcohol → pharmacodynamic
        {
            "drug_a_smiles": "CN(C)C(=N)NC(=N)N",            # metformin
            "drug_b_smiles": "CCO",                           # ethanol
            "drug_a_id": "DB00331",
            "drug_b_id": "DB00898",
            "label": 1,
            "interaction_type": "pharmacodynamic",
        },
        # Ibuprofen + Paracetamol → generally safe
        {
            "drug_a_smiles": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # ibuprofen
            "drug_b_smiles": "CC(=O)Nc1ccc(O)cc1",           # paracetamol
            "drug_a_id": "DB01050",
            "drug_b_id": "DB00316",
            "label": 0,
            "interaction_type": "unknown",
        },
    ]
    return pd.DataFrame(samples)
