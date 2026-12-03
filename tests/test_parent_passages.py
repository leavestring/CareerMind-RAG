import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from parent_passages import expand_evidence_groups


class ParentPassageTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data_dir = Path(folder.name)
        self.child = "核心条件：每周至少出勤四天。"
        self.document = f"岗位介绍。\n\n{self.child}\n\n实习周期至少五个月。"
        (self.data_dir / "processed").mkdir()
        records = [
            {"id": "document:page:1", "text": self.document},
            {"id": "document:page:2", "text": "不能出现在当前页的正文。"},
        ]
        (self.data_dir / "processed" / "documents.jsonl").write_text(
            "\n".join(json.dumps(record) for record in records), encoding="utf-8",
        )

    def evidence(self, category):
        start = self.document.index(self.child)
        return {"id": "S1", "document_id": "document:page:1", "category": category, "text": self.child,
                "char_start": start, "char_end": start + len(self.child)}

    def test_multifield_job_uses_same_document_with_accurate_offsets(self):
        item = self.evidence("招聘JD")
        child_start, child_end = item["char_start"], item["char_end"]

        expand_evidence_groups([(None, [item])], "每周需要到岗几天，实习几个月？", self.data_dir, 1500)

        self.assertEqual(item["text"], self.document)
        self.assertEqual(item["text"], self.document[item["char_start"]:item["char_end"]])
        self.assertEqual((item["child_char_start"], item["child_char_end"]), (child_start, child_end))

    def test_single_field_job_keeps_child_and_stale_anchor_falls_back(self):
        item = self.evidence("招聘JD")
        original = dict(item)
        expand_evidence_groups([(None, [item])], "每周需要到岗几天？", self.data_dir, 1500)
        self.assertEqual(item, original)

        stale = {**self.evidence("个人项目资料"), "text": "新版本中的正文。"}
        original = dict(stale)
        expand_evidence_groups([(None, [stale])], "项目如何设计？", self.data_dir, 1500)
        self.assertEqual(stale, original)

    def test_expansion_respects_group_budget_and_retains_other_evidence(self):
        item = self.evidence("面试经验")
        other = {**self.evidence("技术文档"), "text": "另一条证据。"}
        budget = len(self.child) + len(other["text"]) + 8
        expand_evidence_groups([(None, [item, other])], "怎么准备？", self.data_dir, budget)

        self.assertIn(self.child, item["text"])
        self.assertLessEqual(len(item["text"]) + len(other["text"]), budget)
        self.assertEqual(other["text"], "另一条证据。")


if __name__ == "__main__":
    unittest.main()
