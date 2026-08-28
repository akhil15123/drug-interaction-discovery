"""
Drug-Protein-Disease Knowledge Graph.

Builds an in-memory graph (NetworkX) from DrugBank / ChEMBL / STRING data.
Supports multi-hop reasoning: Drug A → inhibits Enzyme X → metabolizes Drug B.

For production, swap the NetworkX backend for Neo4j (see connect_neo4j()).
"""

import networkx as nx
import json
from pathlib import Path
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class KGNode:
    node_id: str
    node_type: str          # 'drug' | 'protein' | 'disease' | 'pathway'
    name: str
    properties: dict = field(default_factory=dict)


@dataclass
class KGEdge:
    source: str
    target: str
    relation: str           # 'inhibits' | 'activates' | 'metabolizes' | 'treats' | 'causes'
    confidence: float = 1.0
    source_db: str = ""
    pmids: list[str] = field(default_factory=list)


class DrugKnowledgeGraph:
    """
    Heterogeneous graph: Drug ↔ Protein ↔ Disease ↔ Pathway

    Key relation types:
      drug  --[inhibits/activates]--> protein (target interaction)
      drug  --[metabolized_by]------> protein (CYP enzyme metabolism)
      drug  --[treats]--------------> disease
      drug  --[interacts_with]------> drug    (known DDI)
      protein--[part_of]------------> pathway
    """

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self._node_index: dict[str, KGNode] = {}

    def add_node(self, node: KGNode):
        self._node_index[node.node_id] = node
        self.graph.add_node(
            node.node_id,
            type=node.node_type,
            name=node.name,
            **node.properties,
        )

    def add_edge(self, edge: KGEdge):
        self.graph.add_edge(
            edge.source,
            edge.target,
            relation=edge.relation,
            confidence=edge.confidence,
            source_db=edge.source_db,
            pmids=edge.pmids,
        )

    def get_drug_targets(self, drug_id: str) -> list[dict]:
        targets = []
        for _, target, data in self.graph.out_edges(drug_id, data=True):
            if data.get("relation") in ("inhibits", "activates", "binds"):
                node = self._node_index.get(target)
                if node and node.node_type == "protein":
                    targets.append({"protein_id": target, "name": node.name, **data})
        return targets

    def find_shared_targets(self, drug_a: str, drug_b: str) -> list[dict]:
        """Proteins targeted by both drugs — key DDI mechanism."""
        targets_a = {e[1] for e in self.graph.out_edges(drug_a)}
        targets_b = {e[1] for e in self.graph.out_edges(drug_b)}
        shared = targets_a & targets_b
        return [
            {"protein_id": t, "name": self._node_index.get(t, KGNode(t, "protein", t)).name}
            for t in shared
        ]

    def find_metabolic_competition(self, drug_a: str, drug_b: str) -> list[dict]:
        """
        CYP enzyme competition: if both drugs are metabolized by the same enzyme,
        one can slow the clearance of the other.
        """
        enzymes_a = {
            target
            for _, target, data in self.graph.out_edges(drug_a, data=True)
            if data.get("relation") == "metabolized_by"
        }
        enzymes_b = {
            target
            for _, target, data in self.graph.out_edges(drug_b, data=True)
            if data.get("relation") == "metabolized_by"
        }
        shared = enzymes_a & enzymes_b
        return [
            {"enzyme_id": e, "name": self._node_index.get(e, KGNode(e, "protein", e)).name}
            for e in shared
        ]

    def shortest_interaction_path(self, drug_a: str, drug_b: str, max_hops: int = 3) -> list:
        """Return the shortest path connecting two drugs in the KG."""
        try:
            paths = nx.single_source_shortest_path(
                self.graph.to_undirected(), drug_a, cutoff=max_hops
            )
            path = paths.get(drug_b, [])
            return [
                {
                    "node_id": n,
                    "name": self._node_index.get(n, KGNode(n, "?", n)).name,
                    "type": self._node_index.get(n, KGNode(n, "?", n)).node_type,
                }
                for n in path
            ]
        except nx.NodeNotFound:
            return []

    def build_interaction_context(self, drug_a_id: str, drug_b_id: str) -> dict:
        """
        Aggregate all KG evidence for a drug pair.
        Used as context for the LLM explanation layer.
        """
        return {
            "shared_targets": self.find_shared_targets(drug_a_id, drug_b_id),
            "metabolic_competition": self.find_metabolic_competition(drug_a_id, drug_b_id),
            "interaction_path": self.shortest_interaction_path(drug_a_id, drug_b_id),
        }

    def save(self, path: str):
        data = nx.node_link_data(self.graph)
        Path(path).write_text(json.dumps(data, indent=2))
        logger.info(f"KG saved to {path} ({self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges)")

    def load(self, path: str):
        data = json.loads(Path(path).read_text())
        self.graph = nx.node_link_graph(data, directed=True, multigraph=True)
        logger.info(f"KG loaded from {path}")


def build_sample_kg() -> DrugKnowledgeGraph:
    """Tiny sample KG for testing without external data."""
    kg = DrugKnowledgeGraph()

    # Drugs
    for d_id, name in [("DB00682", "Warfarin"), ("DB00945", "Aspirin"), ("DB00331", "Metformin")]:
        kg.add_node(KGNode(d_id, "drug", name))

    # Proteins (CYP enzymes + targets)
    for p_id, name in [
        ("P11712", "CYP2C9"), ("P08684", "CYP3A4"), ("P05177", "CYP1A2"),
        ("P23219", "COX-1"), ("P35354", "COX-2"),
    ]:
        kg.add_node(KGNode(p_id, "protein", name))

    # Diseases
    kg.add_node(KGNode("D001281", "disease", "Atrial Fibrillation"))
    kg.add_node(KGNode("D003924", "disease", "Diabetes Mellitus Type 2"))

    # Edges
    kg.add_edge(KGEdge("DB00682", "P11712", "metabolized_by", confidence=0.95, source_db="DrugBank"))
    kg.add_edge(KGEdge("DB00945", "P11712", "inhibits", confidence=0.9, source_db="DrugBank"))
    kg.add_edge(KGEdge("DB00945", "P23219", "inhibits", confidence=0.99, source_db="DrugBank"))
    kg.add_edge(KGEdge("DB00945", "P35354", "inhibits", confidence=0.85, source_db="DrugBank"))
    kg.add_edge(KGEdge("DB00682", "D001281", "treats", confidence=1.0, source_db="DrugBank"))
    kg.add_edge(KGEdge("DB00331", "D003924", "treats", confidence=1.0, source_db="DrugBank"))
    # Known DDI
    kg.add_edge(KGEdge("DB00682", "DB00945", "interacts_with", confidence=0.97,
                        source_db="DrugBank", pmids=["12345678"]))

    return kg
