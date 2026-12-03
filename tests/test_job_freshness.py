import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer
from unittest.mock import Mock, patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ask
import job_freshness as jobs
from web_app import Handler, ask_index

NOW = datetime(2026, 12, 3, 5, tzinfo=timezone.utc)
APPLE_ID = "200691894-3715"
APPLE = f"https://jobs.apple.com/en-us/details/{APPLE_ID}/global-sourcing-and-supply-manager-intern?team=STDNT"


def posting(title="Apple 全球采购与供应管理实习生", **changes):
    return {
        "title": title,
        "source_url": APPLE,
        "path": "raw/招聘JD/apple-sourcing.md",
        "category": "招聘JD",
        "status": "saved",
        "posting_status": "availability_unverified",
        "job": {"type": "实习", "cities": ["武汉"]},
        **changes,
    }


def html(job_number=APPLE_ID, active=True, body=""):
    state = {"loaderData": {"jobDetails": {"jobsData": {
        "jobNumber": job_number, "postingTitle": "Intern",
        "selectedLocation": {"active": active},
    }}}}
    return (
        f'<script>{jobs.APPLE_HYDRATION}{json.dumps(json.dumps(state))});</script>'
        f"<main>{body}</main>"
    ).encode()


class FreshJobsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)

    def save(self, entries):
        file = self.data / "sources.json"
        file.write_text(json.dumps({"entries": entries}, ensure_ascii=False), encoding="utf8")
        return file

    def test_current_only_recently_proven_open_with_matching_conditions(self):
        today = NOW.isoformat()
        entries = [
            posting("当前符合且开放", posting_status="open", last_verified_at=today),
            posting("已关岗位", posting_status="closed", last_verified_at=today),
            posting("截止岗位", posting_status="open", last_verified_at=today, application_deadline="2026-12-02"),
            posting("超过七天", posting_status="open", last_verified_at=(NOW-timedelta(days=8)).isoformat()),
            posting("未来日期", posting_status="open", last_verified_at=(NOW+timedelta(days=1)).isoformat()),
            posting("状态未知", last_verified_at=today),
            posting("无可核验官方来源", posting_status="open", last_verified_at=today, source_url="https://example.com/"),
            posting("城市不符岗位", posting_status="open", last_verified_at=today,
                    job={"type": "实习", "cities": ["上海"]}),
        ]
        self.save(entries)
        fetch = Mock()
        result = jobs.answer_live("现在武汉有哪些实习岗位能投？", self.data, NOW, fetch)
        self.assertEqual([x["title"] for x in result["sources"] if x["posting_status"] == "open"],
                         ["当前符合且开放"])
        pending = {x["title"] for x in result["sources"] if x["posting_status"] == "unverified"}
        self.assertTrue(pending)
        self.assertFalse(pending & {"已关岗位", "截止岗位", "城市不符岗位", "无可核验官方来源"})
        self.assertTrue(any("不是可投推荐" in item["text"] for item in result["answer"]))
        fetch.assert_not_called()

    def test_deadline_is_optional_but_malformed_values_fail_closed(self):
        e = posting(posting_status="verified_open", last_verified_at="2026-12-03",
                    application_deadline="2026-12-03")
        self.assertEqual(jobs.snapshot_status(e, NOW), "open")
        bad = {**e, "application_deadline": "约12月"}
        self.assertEqual(jobs.snapshot_status(bad, NOW), "unverified")

    def test_historical_answer_discloses_unverified_status_of_cited_job(self):
        self.save([posting()])
        result = {"answer": [{"text": "岗位要求", "sources": ["S1"]}], "sources": [
            {"id": "S1", "category": "招聘JD", "url": APPLE},
        ], "insufficient_evidence": False}
        jobs.label_historical_postings(result, self.data, NOW)
        self.assertEqual(result["sources"][0]["posting_status"], "unverified")
        self.assertIn("当前投递状态未核实", result["availability_notices"][0]["text"])
        self.assertEqual(result["availability_notices"][0]["sources"], ["S1"])

    def test_historical_questions_keep_existing_route(self):
        for q in ("Apple 全球采购与供应管理实习生通常要求什么？", "我2027届想找杭州核算会计校招。"):
            self.assertIsNone(jobs.answer_live(q, self.data, NOW))

    def test_exact_job_live_requires_identity_and_active_application_control(self):
        source = self.save([posting()])
        old = source.read_bytes()
        q = f"{APPLE_ID} 现在还能投吗？"
        for payload, expected in (
            (None, "unverified"), (b"<html>Search jobs</html>", "unverified"),
            (html(body="<p>Details available</p>"), "unverified"),
            (html(job_number="200690042-3715", body="<button>Submit Resume</button>"), "unverified"),
            (html(body="<button disabled>Submit Resume</button>"), "unverified"),
            (html(active=False), "closed"),
            (html(body="<button>Submit Resume</button>"), "open"),
        ):
            with self.subTest(expected=expected):
                fetch = Mock(return_value=payload)
                result = jobs.answer_live(q, self.data, NOW, fetch)
                self.assertEqual(result["sources"][0]["posting_status"], expected)
                fetch.assert_called_once_with(APPLE)
        self.assertEqual(source.read_bytes(), old, "Read-only on-demand verification")

    def test_question_urls_are_not_fetch_targets(self):
        self.save([posting()])
        for url in ("https://127.0.0.1/test", "https://jobs.apple.com.evil.test/test", "https://example.com/test"):
            fake_fetch = Mock()
            result = jobs.answer_live(f"{url} 这条还能投吗？", self.data, NOW, fake_fetch)
            fake_fetch.assert_not_called()
            self.assertIn("当前状态未核实", result["answer"][0]["text"])

    def test_http_client_neither_follows_redirect_nor_uses_request_query(self):
        response = Mock()
        response.open.side_effect = HTTPError(APPLE, 302, "Found", {}, None)
        with patch("job_freshness.build_opener", return_value=response) as build:
            self.assertIsNone(jobs.fetch_apple(APPLE))
        proxy, redirect = build.call_args.args
        self.assertEqual(proxy.proxies, {})
        self.assertIsNone(redirect.redirect_request(None, None, 302, None, {}, "https://127.0.0.1"))
        self.assertEqual(response.open.call_args.args[0].full_url, APPLE.split("?")[0])

    def test_cli_named_job_uses_mocked_web_without_retrieval_or_llm(self):
        self.save([posting()])
        args = [str(Path(ask.__file__)), f"{APPLE_ID} 还在招吗", "--data-dir", str(self.data), "--provider", "api", "--json"]
        stdout = io.StringIO()
        with patch.object(sys, "argv", args), patch.dict(os.environ, {}, clear=True), redirect_stdout(stdout), \
                patch("ask.select_evidence") as select, patch("job_freshness.fetch_apple", return_value=html(
                    body="<button>Submit Resume</button>"
                )) as fetch:
            self.assertEqual(ask.main(), 0)
        select.assert_not_called()
        fetch.assert_called_once_with(APPLE)
        self.assertEqual(json.loads(stdout.getvalue())["answer_mode"], "job_availability")

    def test_web_entry_does_not_use_general_model_for_live_questions(self):
        self.save([posting()])
        with patch("web_app.DATA", self.data), patch("web_app.model_backend") as model, \
                patch("web_app.select_evidence") as select, patch("job_freshness.fetch_apple", return_value=None):
            result = ask_index({"question": f"{APPLE_ID} 这条还能投吗？"})
        model.assert_not_called()
        select.assert_not_called()
        self.assertEqual(result["answer_mode"], "job_availability")
        self.assertEqual(result["sources"][0]["posting_status"], "unverified")
        self.assertEqual(result["sources"][0]["url"], APPLE)


    def test_http_api_returns_official_check_results_without_model_configuration(self):
        self.save([posting()])
        request_body = json.dumps({"question": f"{APPLE_ID} 这条还能投吗？"}).encode()
        with patch("web_app.DATA", self.data), patch("job_freshness.fetch_apple", return_value=None), \
                ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                request = Request(f"http://127.0.0.1:{server.server_port}/api/ask",
                                  data=request_body, headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=3) as response:
                    result = json.loads(response.read())
                    self.assertEqual(response.status, 200)
            finally:
                server.shutdown()
                thread.join(timeout=3)
        self.assertEqual(result["answer_mode"], "job_availability")
        self.assertEqual(result["evidence"][0]["url"], APPLE)


if __name__ == "__main__":
    unittest.main()
