import json
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from web_app import ask_index


class WebAnswerTests(unittest.TestCase):
    question = "水的化学式是什么？"

    def ask(self, groups, *responses):
        chat = Mock()
        chat.complete.side_effect = responses
        opened = []

        @contextmanager
        def backend():
            opened.append(True)
            yield chat

        with patch("web_app.select_evidence", return_value=groups), patch(
            "web_app.model_backend", return_value=backend
        ):
            result = ask_index({"question": self.question, "config": {"provider": "api"}})
        self.assertEqual(opened, [True])
        return result, chat

    def test_general_answer_when_retrieval_is_empty(self):
        result, chat = self.ask([], "水的化学式是 H₂O。")
        self.assertEqual(result["answer_mode"], "general")
        self.assertEqual(result["answer"], [{"text": "水的化学式是 H₂O。", "sources": []}])
        self.assertFalse(result["insufficient_evidence"])
        self.assertEqual(result["sources"], [])
        messages, schema, _ = chat.complete.call_args.args
        self.assertEqual(messages[-1]["content"], self.question)
        self.assertIsNone(schema)

    def test_weak_retrieval_falls_back_without_citing_retrieved_text(self):
        groups = [(None, [{"id": "S1", "title": "简历示例", "text": "简历应写清项目经历。", "category": "实习经验"}])]
        result, chat = self.ask(groups, '{"paragraphs":[]}', "水的化学式是 H₂O。")
        self.assertEqual(result["answer_mode"], "general")
        self.assertEqual(result["evidence_count"], 1)
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["sources"], [])
        self.assertEqual(chat.complete.call_count, 2)

    def test_grounded_answer_keeps_its_citations(self):
        groups = [(None, [{"id": "S1", "title": "化学", "text": "水的化学式为 H₂O。", "category": "技术文档"}])]
        response = json.dumps({"paragraphs": [{"text": "水的化学式为 H₂O。", "sources": ["S1"]}]})
        result, chat = self.ask(groups, response)
        self.assertEqual(result["answer_mode"], "generated")
        self.assertEqual(result["sources"][0]["id"], "S1")
        chat.complete.assert_called_once()
