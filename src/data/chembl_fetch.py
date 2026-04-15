"""
Fetch drug data from ChEMBL REST API (free, no key required).
Builds a local CSV of drug pairs + known interactions for training.
"""

import requests
import pandas as pd
import time
from pathlib import Path
from loguru import logger
from typing import Optional


CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"


def get_drug_by_name(name: str) -> Optional[dict]:
    url = f"{CHEMBL_BASE}/molecule.json"
    params = {"pref_name__iexact": name, "molecule_type": "Small molecule"}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        results = resp.json().get("molecules", [])
        if results:
            mol = results[0]
            return {
                "chembl_id": mol["molecule_chembl_id"],
                "name": mol.get("pref_name", name),
                "smiles": mol.get("molecule_structures", {}).get("canonical_smiles"),
                "mw": mol.get("molecule_properties", {}).get("full_mwt"),
                "alogp": mol.get("molecule_properties", {}).get("alogp"),
            }
    except Exception as e:
        logger.error(f"ChEMBL lookup failed for {name}: {e}")
    return None


def get_drug_by_chembl_id(chembl_id: str) -> Optional[dict]:
    url = f"{CHEMBL_BASE}/molecule/{chembl_id}.json"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        mol = resp.json()
        return {
            "chembl_id": mol["molecule_chembl_id"],
            "name": mol.get("pref_name", chembl_id),
            "smiles": mol.get("molecule_structures", {}).get("canonical_smiles"),
        }
    except Exception as e:
        logger.error(f"ChEMBL lookup failed for {chembl_id}: {e}")
    return None


def search_drug_targets(chembl_id: str, limit: int = 20) -> list[dict]:
    """Return protein targets that a drug acts on."""
    url = f"{CHEMBL_BASE}/mechanism.json"
    params = {"molecule_chembl_id": chembl_id, "limit": limit}
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return resp.json().get("mechanisms", [])
    except Exception as e:
        logger.error(f"Target lookup failed for {chembl_id}: {e}")
    return []


def build_drug_database(drug_names: list[str], output_path: str = "data/drugs.csv") -> pd.DataFrame:
    """
    Given a list of drug names, fetch SMILES + metadata from ChEMBL
    and save to CSV. Run this once to build your local drug database.
    """
    rows = []
    for name in drug_names:
        logger.info(f"Fetching: {name}")
        drug = get_drug_by_name(name)
        if drug and drug.get("smiles"):
            rows.append(drug)
        time.sleep(0.3)  # be polite to the API

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} drugs to {output_path}")
    return df


STARTER_DRUGS = [
    "Warfarin", "Aspirin", "Metformin", "Ibuprofen", "Paracetamol",
    "Atorvastatin", "Simvastatin", "Amoxicillin", "Ciprofloxacin",
    "Omeprazole", "Lisinopril", "Amlodipine", "Metoprolol", "Furosemide",
    "Sertraline", "Fluoxetine", "Diazepam", "Alprazolam", "Morphine",
    "Codeine", "Tramadol", "Gabapentin", "Pregabalin", "Lithium",
]


if __name__ == "__main__":
    df = build_drug_database(STARTER_DRUGS, "data/drugs.csv")
    print(df[["name", "chembl_id", "smiles"]].to_string())
