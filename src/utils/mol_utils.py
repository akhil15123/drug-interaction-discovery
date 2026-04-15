"""RDKit molecular utilities — SMILES parsing, feature extraction, validation."""

from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, Draw
from rdkit.Chem.rdMolDescriptors import CalcTPSA
import numpy as np
from typing import Optional


ATOM_FEATURES = {
    "atomic_num": list(range(1, 119)),
    "degree": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "implicit_valence": [0, 1, 2, 3, 4, 5, 6],
    "formal_charge": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    "num_Hs": [0, 1, 2, 3, 4],
    "hybridization": [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ],
    "is_aromatic": [False, True],
    "is_in_ring": [False, True],
}

BOND_FEATURES = {
    "bond_type": [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ],
    "is_conjugated": [False, True],
    "is_in_ring": [False, True],
    "stereo": [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOANY,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
    ],
}


def one_hot(value, choices: list) -> list[int]:
    encoding = [0] * (len(choices) + 1)  # +1 for "other"
    idx = choices.index(value) if value in choices else len(choices)
    encoding[idx] = 1
    return encoding


def atom_features(atom) -> np.ndarray:
    features = (
        one_hot(atom.GetAtomicNum(), ATOM_FEATURES["atomic_num"])
        + one_hot(atom.GetDegree(), ATOM_FEATURES["degree"])
        + one_hot(atom.GetImplicitValence(), ATOM_FEATURES["implicit_valence"])
        + one_hot(atom.GetFormalCharge(), ATOM_FEATURES["formal_charge"])
        + one_hot(atom.GetTotalNumHs(), ATOM_FEATURES["num_Hs"])
        + one_hot(atom.GetHybridization(), ATOM_FEATURES["hybridization"])
        + [int(atom.GetIsAromatic())]
        + [int(atom.IsInRing())]
    )
    return np.array(features, dtype=np.float32)


def bond_features(bond) -> np.ndarray:
    features = (
        one_hot(bond.GetBondType(), BOND_FEATURES["bond_type"])
        + [int(bond.GetIsConjugated())]
        + [int(bond.IsInRing())]
        + one_hot(bond.GetStereo(), BOND_FEATURES["stereo"])
    )
    return np.array(features, dtype=np.float32)


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    mol = Chem.RemoveHs(mol)
    return mol


def compute_descriptors(smiles: str) -> dict:
    """Compute standard Lipinski/physicochemical descriptors."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    return {
        "molecular_weight": Descriptors.MolWt(mol),
        "logp": Descriptors.MolLogP(mol),
        "hbd": Descriptors.NumHDonors(mol),
        "hba": Descriptors.NumHAcceptors(mol),
        "tpsa": CalcTPSA(mol),
        "rotatable_bonds": Descriptors.NumRotatableBonds(mol),
        "aromatic_rings": Descriptors.NumAromaticRings(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
    }


def atom_feature_dim() -> int:
    return (
        len(ATOM_FEATURES["atomic_num"]) + 1
        + len(ATOM_FEATURES["degree"]) + 1
        + len(ATOM_FEATURES["implicit_valence"]) + 1
        + len(ATOM_FEATURES["formal_charge"]) + 1
        + len(ATOM_FEATURES["num_Hs"]) + 1
        + len(ATOM_FEATURES["hybridization"]) + 1
        + 1  # is_aromatic
        + 1  # is_in_ring
    )


def bond_feature_dim() -> int:
    return (
        len(BOND_FEATURES["bond_type"]) + 1
        + 1  # is_conjugated
        + 1  # is_in_ring
        + len(BOND_FEATURES["stereo"]) + 1
    )
