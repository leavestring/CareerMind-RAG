import sys
import unittest
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient, models

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recall_channels import expand_query, keyword_candidates, reciprocal_rank_fusion
from search_documents import candidate_filter


class RecallTests(unittest.TestCase):
    def test_rrf_merges_contributions_and_ranks_by_position(self):
        def candidate(point_id):
            return {"point_id": point_id, "text": point_id}

        results = reciprocal_rank_fusion({
            "dense": [candidate("dense"), candidate("shared")],
            "keyword": [candidate("keyword"), candidate("shared")],
            "expanded_dense": [candidate("shared")],
        }, 3)

        self.assertEqual([item["point_id"] for item in results], ["shared", "dense", "keyword"])
        self.assertEqual(results[0]["channel_ranks"], {"dense": 2, "keyword": 2, "expanded_dense": 1})
        self.assertAlmostEqual(results[0]["rrf_score"], 2 / 62 + 1 / 61)

    def test_keyword_channel_respects_allowed_sources(self):
        with closing(QdrantClient(":memory:")) as db:
            db.create_collection("docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
            db.upsert("docs", [
                models.PointStruct(id=index, vector=[1.0, 0.0], payload={
                    "source_id": source, "text": "PowerShell 审批模式",
                    "metadata": {"title": "使用说明", "category": category},
                })
                for index, (source, category) in enumerate([("allowed", "资料"), ("other", "资料"), ("allowed", "JD")])
            ])
            selected = keyword_candidates(db, "docs", "PowerShell 审批",
                                           candidate_filter("资料", None, ["allowed"]), 5)

        self.assertEqual([item["point_id"] for item in selected], ["0"])

    def test_expansion_retains_original_and_adds_aliases_only_on_match(self):
        query = "ReAct 如何使用环境反馈？"
        self.assertTrue(expand_query(query).startswith(query))
        self.assertIn("observation", expand_query(query))
        self.assertIsNone(expand_query("PowerShell"))


if __name__ == "__main__":
    unittest.main()
