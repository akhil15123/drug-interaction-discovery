"""
Streamlit UI for the Drug Interaction Discovery Engine.

Run:
    streamlit run app.py
"""

import os
import streamlit as st
import torch
import py3Dmol
from rdkit import Chem
from rdkit.Chem import Draw, AllChem
import io

from src.models.gnn import DDIPredictor
from src.models.knowledge_graph import build_sample_kg
from src.data.dataset import DrugGraph, DDIDataset
from src.data.chembl_fetch import get_drug_by_name
from src.rag.pubmed import DrugInteractionRAG
from src.rag.explainer import explain_interaction
from src.utils.mol_utils import compute_descriptors
from inference import predict

st.set_page_config(
    page_title="Drug Interaction Discovery Engine",
    page_icon="🧬",
    layout="wide",
)

st.title("Drug Interaction Discovery Engine")
st.caption("GNN + Knowledge Graph + LLM — powered by Claude")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    checkpoint = st.text_input("Model checkpoint path", value="checkpoints/best_model.pt")
    threshold = st.slider("Interaction probability threshold", 0.0, 1.0, 0.5, 0.05)
    explain = st.checkbox("Generate LLM explanation (requires ANTHROPIC_API_KEY)", value=True)
    st.markdown("---")
    st.markdown("**Data sources:** ChEMBL, DrugBank, PubMed")

# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(ckpt_path: str):
    device = torch.device("cpu")
    model = DDIPredictor(hidden_dim=256, num_layers=5).to(device)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        return model, ckpt.get("auroc", None)
    return model, None

@st.cache_resource
def load_kg():
    return build_sample_kg()

model, model_auroc = load_model(checkpoint)
kg = load_kg()

if model_auroc:
    st.sidebar.success(f"Model loaded (AUROC={model_auroc:.4f})")
else:
    st.sidebar.warning("Using untrained model — predictions are random")

# ── Drug input ────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("Drug A")
    drug_a_name = st.text_input("Name (e.g. Warfarin)", value="Warfarin", key="drug_a")
    smiles_a_override = st.text_input("or paste SMILES directly", key="smi_a")

with col2:
    st.subheader("Drug B")
    drug_b_name = st.text_input("Name (e.g. Aspirin)", value="Aspirin", key="drug_b")
    smiles_b_override = st.text_input("or paste SMILES directly", key="smi_b")

predict_btn = st.button("Predict Interaction", type="primary", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────────────────
if predict_btn:
    with st.spinner("Resolving drugs..."):
        def resolve(name, smiles_override):
            if smiles_override.strip():
                return "custom", name or "Custom Drug", smiles_override.strip()
            drug = get_drug_by_name(name)
            if drug and drug.get("smiles"):
                return drug["chembl_id"], drug["name"], drug["smiles"]
            st.error(f"Could not find '{name}'. Try pasting a SMILES string instead.")
            st.stop()

        id_a, name_a, smi_a = resolve(drug_a_name, smiles_a_override)
        id_b, name_b, smi_b = resolve(drug_b_name, smiles_b_override)

    with st.spinner("Running GNN prediction..."):
        result = predict(model, smi_a, smi_b, id_a, id_b)

    # ── Results header ─────────────────────────────────────────────────────────
    st.markdown("---")
    prob = result["interaction_probability"]
    color = "red" if prob > threshold else "green"
    label = "INTERACTION DETECTED" if prob > threshold else "NO INTERACTION"

    st.markdown(f"## :{color}[{label}]")

    m1, m2, m3 = st.columns(3)
    m1.metric("Probability", f"{prob:.1%}")
    m2.metric("Type", result["interaction_type"].capitalize())
    m3.metric("Type Confidence", f"{result['type_confidence']:.1%}")

    # ── Molecular structures ────────────────────────────────────────────────────
    st.markdown("### Structures")
    sc1, sc2 = st.columns(2)

    def draw_mol(smiles, name):
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            img = Draw.MolToImage(mol, size=(300, 200))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        return None

    with sc1:
        img = draw_mol(smi_a, name_a)
        if img:
            st.image(img, caption=name_a)
        desc_a = compute_descriptors(smi_a)
        st.json(desc_a)

    with sc2:
        img = draw_mol(smi_b, name_b)
        if img:
            st.image(img, caption=name_b)
        desc_b = compute_descriptors(smi_b)
        st.json(desc_b)

    # ── Knowledge Graph evidence ────────────────────────────────────────────────
    st.markdown("### Knowledge Graph Evidence")
    kg_ctx = kg.build_interaction_context(id_a, id_b)

    kc1, kc2, kc3 = st.columns(3)
    with kc1:
        st.markdown("**Shared Protein Targets**")
        if kg_ctx["shared_targets"]:
            for t in kg_ctx["shared_targets"]:
                st.write(f"- {t['name']}")
        else:
            st.write("None found")

    with kc2:
        st.markdown("**Metabolic Competition (CYP)**")
        if kg_ctx["metabolic_competition"]:
            for e in kg_ctx["metabolic_competition"]:
                st.write(f"- {e['name']}")
        else:
            st.write("None found")

    with kc3:
        st.markdown("**Interaction Path**")
        if kg_ctx["interaction_path"]:
            path = " → ".join(n["name"] for n in kg_ctx["interaction_path"])
            st.write(path)
        else:
            st.write("No path found")

    # ── LLM Explanation ────────────────────────────────────────────────────────
    if explain:
        if not os.getenv("ANTHROPIC_API_KEY"):
            st.warning("Set ANTHROPIC_API_KEY in your .env file to enable explanations.")
        else:
            with st.spinner("Building PubMed index and generating explanation..."):
                rag = DrugInteractionRAG()
                rag.build_index(name_a, name_b)
                expl = explain_interaction(
                    drug_a=name_a, drug_b=name_b,
                    drug_a_id=id_a, drug_b_id=id_b,
                    interaction_prob=prob,
                    interaction_type=result["interaction_type"],
                    kg_context=kg_ctx,
                    rag=rag,
                )

            st.markdown("### Clinical Explanation")
            severity_color = {"severe": "red", "moderate": "orange", "mild": "blue", "none": "green"}.get(
                expl["severity"], "gray"
            )
            st.markdown(f"**Severity:** :{severity_color}[{expl['severity'].upper()}]")
            st.info(expl["explanation"])
