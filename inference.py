"""
Inference pipeline — given two drug SMILES (or names), predict interaction
and generate an explanation.

Usage:
    python inference.py --drug_a "Warfarin" --drug_b "Aspirin"
    python inference.py --smiles_a "CC..." --smiles_b "CC(=O)Oc1..."
    python inference.py --checkpoint checkpoints/best_model.pt --drug_a "Metformin" --drug_b "Ibuprofen"
"""

import argparse
import torch
from torch_geometric.data import Batch, Data
from loguru import logger

from src.models.gnn import DDIPredictor
from src.models.knowledge_graph import build_sample_kg
from src.data.dataset import DrugGraph, DDIDataset
from src.data.chembl_fetch import get_drug_by_name
from src.rag.pubmed import DrugInteractionRAG
from src.rag.explainer import explain_interaction


INTERACTION_TYPES = DDIDataset.INTERACTION_TYPES


def resolve_drug(name: str = None, smiles: str = None) -> tuple[str, str, str]:
    """Returns (drug_id, drug_name, smiles)."""
    if smiles:
        return ("unknown", name or "Drug", smiles)
    drug = get_drug_by_name(name)
    if drug and drug.get("smiles"):
        return (drug["chembl_id"], drug["name"], drug["smiles"])
    raise ValueError(f"Could not resolve drug: {name}. Try providing --smiles_a/--smiles_b directly.")


def predict(
    model: DDIPredictor,
    smiles_a: str,
    smiles_b: str,
    drug_id_a: str = "unknown",
    drug_id_b: str = "unknown",
    device=None,
) -> dict:
    if device is None:
        device = torch.device("cpu")

    graph_a = DrugGraph.from_smiles(smiles_a, drug_id_a)
    graph_b = DrugGraph.from_smiles(smiles_b, drug_id_b)

    if graph_a is None or graph_b is None:
        raise ValueError("Failed to parse one or both SMILES strings")

    batch_a = Batch.from_data_list([Data(x=graph_a.x, edge_index=graph_a.edge_index, edge_attr=graph_a.edge_attr)]).to(device)
    batch_b = Batch.from_data_list([Data(x=graph_b.x, edge_index=graph_b.edge_index, edge_attr=graph_b.edge_attr)]).to(device)

    model.eval()
    with torch.no_grad():
        out = model(batch_a, batch_b)

    prob = out["interaction_prob"].item()
    type_idx = out["type_logits"].argmax(-1).item()
    return {
        "interaction_probability": prob,
        "predicted_interaction": prob > 0.5,
        "interaction_type": INTERACTION_TYPES[type_idx],
        "type_confidence": torch.softmax(out["type_logits"], -1)[0, type_idx].item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drug_a", default="Warfarin")
    parser.add_argument("--drug_b", default="Aspirin")
    parser.add_argument("--smiles_a", default=None)
    parser.add_argument("--smiles_b", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--no_explain", action="store_true", help="Skip LLM explanation (faster)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load or init model
    model = DDIPredictor(hidden_dim=256, num_layers=5).to(device)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        logger.info(f"Loaded checkpoint: {args.checkpoint} (epoch {ckpt['epoch']}, AUROC={ckpt['auroc']:.4f})")
    else:
        raise SystemExit(
            "A trained --checkpoint is required for predictions. "
            "Use train.py first; random weights are not meaningful."
        )

    # Resolve drugs
    id_a, name_a, smi_a = resolve_drug(args.drug_a, args.smiles_a)
    id_b, name_b, smi_b = resolve_drug(args.drug_b, args.smiles_b)
    logger.info(f"Drug A: {name_a} ({id_a})")
    logger.info(f"Drug B: {name_b} ({id_b})")

    # GNN prediction
    result = predict(model, smi_a, smi_b, id_a, id_b, device)
    print("\n" + "="*60)
    print(f"  {name_a}  ×  {name_b}")
    print("="*60)
    print(f"  Interaction probability : {result['interaction_probability']:.1%}")
    print(f"  Predicted interaction   : {'YES' if result['predicted_interaction'] else 'NO'}")
    print(f"  Interaction type        : {result['interaction_type']} ({result['type_confidence']:.1%} confidence)")

    if not args.no_explain:
        # KG context
        kg = build_sample_kg()
        kg_context = kg.build_interaction_context(id_a, id_b)

        # RAG + LLM explanation
        rag = DrugInteractionRAG()
        rag.build_index(name_a, name_b)

        explanation = explain_interaction(
            drug_a=name_a, drug_b=name_b,
            drug_a_id=id_a, drug_b_id=id_b,
            interaction_prob=result["interaction_probability"],
            interaction_type=result["interaction_type"],
            kg_context=kg_context,
            rag=rag,
        )
        print(f"\n  Severity: {explanation['severity'].upper()}")
        print(f"\n  Explanation:\n  {explanation['explanation']}")
        print("="*60)


if __name__ == "__main__":
    main()
