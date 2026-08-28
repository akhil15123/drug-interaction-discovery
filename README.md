# Drug Interaction Discovery Engine


<!-- portfolio-showcase:start -->
<p align="center">
  <img src="docs/showcase.svg" alt="Biomedical Interaction Explorer synthetic product showcase" width="100%">
</p>
<p align="center"><sub><strong>Portfolio preview:</strong> all names, records, metrics, and scenarios shown above are synthetic. No real user or customer data is included.</sub></p>
<!-- portfolio-showcase:end -->

[![Python validation](https://github.com/akhil15123/drug-interaction-discovery/actions/workflows/ci.yml/badge.svg)](https://github.com/akhil15123/drug-interaction-discovery/actions/workflows/ci.yml)

> **Research prototype only.** This project is not a validated medical device and must not be used to start, stop, or change medication. Verify evidence with a pharmacist or physician.

Explores candidate drug-drug interactions using graph neural networks, a biomedical knowledge graph, and literature-grounded AI explanations.

Built this because existing DDI checkers are either paywalled, outdated, or just return a flat "yes/no" with no reasoning. This one tells you *why* two drugs interact — which enzyme is involved, what the clinical risk is, and which papers back it up.

---

## What it actually does

You give it two drugs. It:

1. Converts each molecule to a graph (atoms = nodes, bonds = edges)
2. Runs both graphs through a shared GIN encoder to get embeddings
3. Fuses the two embeddings and predicts interaction probability + type
4. Looks up both drugs in the knowledge graph to find shared targets, competing CYP enzymes, multi-hop paths
5. Searches PubMed, embeds the abstracts, retrieves the most relevant passages
6. Sends all of that to Claude with a clinical pharmacology prompt and gets back a plain-english explanation with severity and recommended action

The GNN and the LLM work together. The GNN models structural patterns from training data, while the explanation layer summarizes retrieved evidence. Neither output is a clinical conclusion, and retrieved citations still require human verification.

---

## Project layout

```
drug_discovery/
│
├── src/
│   ├── utils/
│   │   └── mol_utils.py          # SMILES → atom/bond features (RDKit)
│   │
│   ├── data/
│   │   ├── dataset.py            # PyG dataset, DrugGraph class
│   │   └── chembl_fetch.py       # pulls SMILES + metadata from ChEMBL API
│   │
│   ├── models/
│   │   ├── gnn.py                # GIN layers, MolecularEncoder, DDIPredictor
│   │   └── knowledge_graph.py    # NetworkX KG, multi-hop queries
│   │
│   └── rag/
│       ├── pubmed.py             # PubMed search + FAISS abstract index
│       └── explainer.py          # Claude prompt + response parsing
│
├── train.py                      # training loop, checkpointing, metrics
├── inference.py                  # CLI — takes two drugs, prints result
└── app.py                        # Streamlit UI
```

---

## Setup

```bash
cd drug_discovery
cp .env.example .env
# fill in ANTHROPIC_API_KEY at minimum
```

```bash
pip install -r requirements.txt
```

If you hit issues with `torch-geometric`, install it manually:

```bash
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
```

---

## Getting training data

The sample data bundled in `dataset.py` has 3 drug pairs — just enough to verify the pipeline runs. For anything real, you need one of these:

**DrugBank** — best option. Free academic license. Download the DDI XML from `go.drugbank.com/releases/latest`, parse out drug pairs + SMILES + interaction types, save as CSV with columns: `drug_a_smiles, drug_b_smiles, drug_a_id, drug_b_id, label, interaction_type`.

**TWOSIDES** — 963 drugs, 1,318 side-effect outcomes for drug pairs. Useful if you want to predict side effects rather than binary interaction.

**DeepDDI** — 192k+ labeled pairs across 86 interaction types. Probably the easiest to work with out of the box.

Once you have a CSV, point `--data` at it:

```bash
python train.py --data data/ddi_pairs.csv --epochs 100
```

---

## Training

```bash
python train.py \
  --data data/ddi_pairs.csv \
  --epochs 100 \
  --batch_size 64 \
  --hidden_dim 256 \
  --num_layers 5
```

Saves best checkpoint to `checkpoints/best_model.pt` based on validation AUROC. Logs loss, AUROC, and AUPRC each epoch.

On a halfway decent GPU, 100 epochs over ~10k pairs takes about 20 minutes. On CPU it's slow but workable for prototyping.

---

## Running a prediction

```bash
# a trained checkpoint is intentionally required
python inference.py --checkpoint checkpoints/best_model.pt \
  --drug_a "Warfarin" --drug_b "Aspirin"

# by SMILES directly (faster, no API call)
python inference.py --checkpoint checkpoints/best_model.pt \
  --smiles_a "CC(=O)Oc1ccccc1C(=O)O" \
  --smiles_b "CN(C)C(=N)NC(=N)N"

# skip the LLM explanation if you just want the experimental score
python inference.py --checkpoint checkpoints/best_model.pt \
  --drug_a "Metformin" --drug_b "Ibuprofen" --no_explain

# load a trained checkpoint
python inference.py \
  --checkpoint checkpoints/best_model.pt \
  --drug_a "Warfarin" \
  --drug_b "Aspirin"
```

The CLI refuses to emit a prediction without a trained checkpoint. This prevents random, untrained weights from being displayed as if they were meaningful biomedical evidence.

---

## Streamlit UI

```bash
streamlit run app.py
```

Opens at `localhost:8501`. Enter drug names or paste SMILES, hit predict, and it shows the probability, 2D structure, KG evidence, and (if `ANTHROPIC_API_KEY` is set) the Claude explanation.

---

## How the GNN works

Each molecule becomes a graph where:
- Nodes = atoms, with a 150-dim feature vector (atomic number, degree, hybridization, aromaticity, etc.)
- Edges = bonds, with features for bond type, conjugation, ring membership, stereo

The encoder is a 5-layer GIN (Graph Isomorphism Network) with edge features via GINEConv, residual connections between layers, and multi-scale pooling (sum + mean + max concatenated). This gives a 256-dim embedding per molecule.

The DDI classifier fuses two drug embeddings as `[h_a | h_b | h_a⊙h_b | |h_a-h_b|]` — the element-wise product captures synergy, the absolute difference captures contrast. Two heads on top: one for binary interaction (BCE loss), one for interaction type (cross-entropy). Total loss is `L_binary + 0.3 × L_type`.

---

## Knowledge graph

Built with NetworkX. Nodes: drugs, proteins, diseases, pathways. Edges: inhibits, activates, metabolized_by, treats, interacts_with.

Two key queries:

- **Shared targets** — if both drugs bind the same protein, there's likely a pharmacodynamic interaction
- **Metabolic competition** — if both drugs are metabolized by the same CYP enzyme (e.g. CYP2C9), one can raise the plasma levels of the other

In production, swap NetworkX for Neo4j for scale. The interface is the same — just point `DrugKnowledgeGraph` at a bolt URI.

---

## Limitations

The GNN was trained on known interactions. It won't catch genuinely novel mechanisms — it interpolates from what it's seen. Treat predictions above 0.8 as a strong signal worth investigating, not a clinical decision.

The LLM explanation is only as good as the PubMed evidence retrieved. If there's no literature on a pair, Claude will say so rather than make something up — but check the retrieved PMIDs anyway.

The knowledge graph is seeded with a small sample. Load the full DrugBank XML to populate it properly.

---

## Dependencies worth knowing about

- `torch-geometric` — the PyG graph learning library. Version matters a lot, match it to your PyTorch version.
- `rdkit` — molecular parsing and feature extraction. Install via conda if pip gives you grief.
- `sentence-transformers` with `allenai-specter` — a model fine-tuned on scientific papers, much better than general-purpose embeddings for biomedical retrieval.
- `faiss-cpu` — approximate nearest neighbor search for the abstract index. Swap for `faiss-gpu` if you have a GPU.
- `biopython` — wraps the NCBI Entrez API for PubMed queries.
