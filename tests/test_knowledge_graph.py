import unittest

from src.models.knowledge_graph import build_sample_kg


class KnowledgeGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_sample_kg()

    def test_shortest_path_respects_cutoff(self) -> None:
        path = self.graph.shortest_interaction_path("DB00682", "DB00945", max_hops=1)
        self.assertEqual([node["node_id"] for node in path], ["DB00682", "DB00945"])

    def test_missing_node_returns_empty_path(self) -> None:
        self.assertEqual(
            self.graph.shortest_interaction_path("DB00682", "missing"), []
        )

    def test_context_has_stable_shape(self) -> None:
        context = self.graph.build_interaction_context("DB00682", "DB00945")
        self.assertEqual(
            set(context),
            {"shared_targets", "metabolic_competition", "interaction_path"},
        )


if __name__ == "__main__":
    unittest.main()
