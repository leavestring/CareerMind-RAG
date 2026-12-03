import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ask import generate_answer, parse_answer
from chat_model import read_streamed_json


def answer(text, sources):
    return json.dumps({"paragraphs": [{"text": text, "sources": sources}]}, ensure_ascii=False)


class FakeChat:
    def __init__(self, *replies):
        self.replies = iter(replies)

    def complete(self, messages, schema, max_tokens):
        return next(self.replies)


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.evidence = {
            "id": "S1",
            "title": "智能体应用开发实习生",
            "category": "招聘JD",
            "text": "线下实习 5 个月及以上，每周至少出勤 4 天。",
            "url": "https://example.com/jd",
        }

    def test_rejects_unknown_citation(self):
        with self.assertRaisesRegex(ValueError, "证据 ID"):
            parse_answer(answer("每周出勤四天。", ["S9"]), {"S1": self.evidence})

    def test_duration_mismatch_falls_back_to_quoted_evidence(self):
        chat = FakeChat(answer("每周至少四天，实习六个月。", ["S1"]))
        result = generate_answer(chat, "每周到岗几天，实习几个月？", [self.evidence], 100)
        self.assertEqual(result["answer_mode"], "extractive")
        self.assertIn(self.evidence["text"].rstrip("。"), result["answer"][0]["text"])
        self.assertEqual(result["sources"][0]["url"], self.evidence["url"])

    def test_retry_then_render_only_valid_source(self):
        chat = FakeChat(answer("有岗位说明。", ["S9"]), answer("每周至少四天。", ["S1", "S1"]))
        result = generate_answer(chat, "这份材料讲了什么？", [self.evidence], 100)
        self.assertEqual(result["answer_mode"], "generated")
        self.assertEqual(result["answer"][0]["sources"], ["S1"])
        self.assertEqual([item["id"] for item in result["sources"]], ["S1"])

    def test_complete_json_does_not_wait_for_extra_tokens(self):
        def events():
            for part in ('{"paragraphs":', '[]}'):
                payload = {"choices": [{"delta": {"content": part}}]}
                yield b"data: " + json.dumps(payload).encode()
            self.fail("continued reading after the JSON object was complete")

        self.assertEqual(json.loads(read_streamed_json(events())), {"paragraphs": []})


if __name__ == "__main__":
    unittest.main()
