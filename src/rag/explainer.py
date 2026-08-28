"""
LLM Explanation Layer — uses Claude to explain predicted drug interactions,
grounded in KG evidence and retrieved PubMed literature.
"""

import os
import anthropic
from loguru import logger
from src.rag.pubmed import DrugInteractionRAG


client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """\
You summarize experimental drug-drug interaction (DDI) evidence for research use.
You will be given:
  1. A predicted interaction between two drugs (with a confidence score)
  2. Evidence from a biomedical knowledge graph (shared targets, metabolic competition)
  3. Relevant passages retrieved from PubMed literature

Your task is to write a clear, evidence-based explanation of:
  - The predicted interaction and its likely mechanism
  - The clinical significance (severity: mild / moderate / severe)
  - Questions a clinician or pharmacist should investigate next

Do not diagnose, prescribe, recommend dose changes, or claim that model output is
medical advice. Be concise (3-5 sentences). Cite only PMIDs present in the supplied
context; never invent a citation.
If the evidence is insufficient, say so clearly rather than speculating.
"""


def explain_interaction(
    drug_a: str,
    drug_b: str,
    drug_a_id: str,
    drug_b_id: str,
    interaction_prob: float,
    interaction_type: str,
    kg_context: dict,
    rag: DrugInteractionRAG,
) -> dict:
    """
    Generate a grounded natural-language explanation for a predicted DDI.

    Returns:
        {
            "explanation": str,
            "severity": str,
            "recommended_action": str,
            "citations": list[str],
        }
    """
    literature = rag.format_context(drug_a, drug_b, top_k=5)

    # Format KG evidence
    kg_lines = []
    if kg_context.get("shared_targets"):
        names = [t["name"] for t in kg_context["shared_targets"]]
        kg_lines.append(f"- Shared protein targets: {', '.join(names)}")
    if kg_context.get("metabolic_competition"):
        enzymes = [e["name"] for e in kg_context["metabolic_competition"]]
        kg_lines.append(f"- Competing for CYP metabolism: {', '.join(enzymes)}")
    if kg_context.get("interaction_path"):
        path = " → ".join(n["name"] for n in kg_context["interaction_path"])
        kg_lines.append(f"- KG path: {path}")
    kg_summary = "\n".join(kg_lines) if kg_lines else "No KG evidence found."

    user_message = f"""\
Drug A: {drug_a} (ID: {drug_a_id})
Drug B: {drug_b} (ID: {drug_b_id})

Predicted interaction probability: {interaction_prob:.1%}
Predicted interaction type: {interaction_type}

Knowledge Graph Evidence:
{kg_summary}

Retrieved Literature:
{literature}

Please provide:
1. A mechanistic explanation of the interaction
2. Clinical severity (mild / moderate / severe / none)
3. Questions for a qualified clinician or pharmacist
4. Key PMIDs supporting your explanation
"""

    logger.info(f"Calling Claude for {drug_a} × {drug_b} explanation")
    response = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    explanation_text = response.content[0].text

    # Parse severity and action from response (simple heuristic)
    severity = "unknown"
    action = "consult a qualified clinician or pharmacist"
    for line in explanation_text.split("\n"):
        l = line.lower()
        if "severe" in l:
            severity = "severe"
        elif "moderate" in l and severity != "severe":
            severity = "moderate"
        elif "mild" in l and severity not in ("severe", "moderate"):
            severity = "mild"
        elif "none" in l and "interaction" in l and severity == "unknown":
            severity = "none"

    return {
        "explanation": explanation_text,
        "severity": severity,
        "recommended_action": action,
        "model": "claude-opus-4-6",
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
