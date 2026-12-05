"""End-to-end tests covering CLI scenarios, pure HTTP API dispatcher, and full compliance lifecycle."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.api import serve_request
from news_vector_rollup.cli import RollupRuntime, run_degraded_scenario, run_demo_scenario


class TestEndToEndRollup(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.runtime = RollupRuntime(root / "e2e.db", root / "snaps")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_demo_scenario_full_lifecycle(self) -> None:
        result = run_demo_scenario()
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["rumor_visible_before_takedown"])
        self.assertFalse(result["rumor_visible_after_takedown"])
        self.assertFalse(result["rumor_visible_after_rollback"])
        self.assertIn("news-20261204-003", result["compaction"]["purged_article_ids"])
        self.assertTrue(result["rollback_receipt"]["compliance_passed"])

    def test_cli_degraded_scenario_exercises_all_guards(self) -> None:
        result = run_degraded_scenario()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["interval_conflicts_caught"], 1)
        self.assertGreater(result["welford_offset_metric_stats"]["variance"], 0.5)
        self.assertTrue(result["zero_vector_quant_record"]["is_zero_vector"])
        self.assertTrue(result["stale_lock_rejected"])
        self.assertEqual(result["stale_error_code"], "STALE_VERSION_CONFLICT")
        self.assertTrue(result["compaction_cache_lifecycle"]["second_cache_hit"])
        self.assertFalse(result["compaction_cache_lifecycle"]["post_watermark_cache_hit"])
        self.assertTrue(result["empty_relevant_search"]["evaluation"]["empty_relevant_guard"])

    def test_http_api_ingest_takedown_compact_rollback_and_query(self) -> None:
        status, health = serve_request(self.runtime, "GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, routes_resp = serve_request(self.runtime, "GET", "/routes")
        self.assertEqual(status, 200)
        route_paths = {r["path"] for r in routes_resp["routes"]}
        self.assertTrue(
            {"/healthz", "/routes", "/api/ingest", "/api/takedown", "/api/compact", "/api/rollback", "/api/query"}
            <= route_paths
        )

        ingest_body = json.dumps(
            {
                "segment_id": "api-seg-1",
                "articles": [
                    {
                        "article_id": "api-1",
                        "version": 1,
                        "title": "央行降准补充市场流动性",
                        "body": "金融机构存款准备金率下调",
                        "channel": "finance",
                        "publish_ts": 1764820000,
                        "effective_from": 1764820000,
                        "effective_to": 1764906400,
                        "hot_score": 95.0,
                        "embedding": [0.8, 0.4, -0.1, 0.2, 0.0, 0.5, -0.2, 0.3],
                    },
                    {
                        "article_id": "api-bad",
                        "version": 1,
                        "title": "违规谣言稿件",
                        "body": "银行暂停房贷传闻",
                        "channel": "finance",
                        "publish_ts": 1764820100,
                        "effective_from": 1764820100,
                        "effective_to": 1764906500,
                        "hot_score": 99.0,
                        "embedding": [0.79, 0.41, -0.12, 0.22, 0.0, 0.48, -0.18, 0.28],
                    },
                ],
            }
        ).encode("utf-8")
        status, ing = serve_request(self.runtime, "POST", "/api/ingest", ingest_body)
        self.assertEqual(status, 200)
        self.assertTrue(ing["published"])
        gen_1 = ing["generation"]["generation_id"]

        td_body = json.dumps({"article_id": "api-bad", "reason": "rumor_retracted", "severity": "P0"}).encode("utf-8")
        status, td = serve_request(self.runtime, "POST", "/api/takedown", td_body)
        self.assertEqual(status, 200)
        self.assertEqual(td["barrier"]["takedown_watermark"], 1)

        status, cmp_res = serve_request(self.runtime, "POST", "/api/compact", b"{}")
        self.assertEqual(status, 200)
        self.assertEqual(cmp_res["compaction"]["purged_article_ids"], ["api-bad"])

        rb_body = json.dumps({"generation_id": gen_1}).encode("utf-8")
        status, rb_res = serve_request(self.runtime, "POST", "/api/rollback", rb_body)
        self.assertEqual(status, 200)
        self.assertEqual(rb_res["masked_taken_down_articles"], ["api-bad"])

        q_body = json.dumps(
            {
                "query_text": "银行 降准 房贷",
                "query_vector": [0.8, 0.4, -0.1, 0.2, 0.0, 0.5, -0.2, 0.3],
                "top_k": 5,
                "relevant_article_ids": ["api-1"],
            }
        ).encode("utf-8")
        status, q_res = serve_request(self.runtime, "POST", "/api/query", q_body)
        self.assertEqual(status, 200)
        self.assertEqual([h["article_id"] for h in q_res["hits"]], ["api-1"])

    def test_http_api_returns_409_on_stale_optimistic_lock_and_404_on_unknown_route(self) -> None:
        body = json.dumps(
            {
                "expected_lock_version": 99,
                "articles": [
                    {
                        "article_id": "stale-1",
                        "version": 1,
                        "title": "过时写入",
                        "body": "内容",
                        "channel": "breaking",
                        "publish_ts": 1764820000,
                        "effective_from": 1764820000,
                        "effective_to": 1764906400,
                        "embedding": [0.1] * 8,
                    }
                ],
            }
        ).encode("utf-8")
        status, err = serve_request(self.runtime, "POST", "/api/ingest", body)
        self.assertEqual(status, 409)
        self.assertEqual(err["error_code"], "STALE_VERSION_CONFLICT")

        status_404, not_found = serve_request(self.runtime, "GET", "/api/does-not-exist")
        self.assertEqual(status_404, 404)
        self.assertEqual(not_found["error_code"], "NOT_FOUND")

    def test_http_api_rejects_malformed_json_and_missing_rollback_id(self) -> None:
        status_bad, err_bad = serve_request(self.runtime, "POST", "/api/ingest", b"{not-json")
        self.assertEqual(status_bad, 400)
        self.assertEqual(err_bad["error_code"], "VALIDATION_ERROR")

        status_rb, err_rb = serve_request(self.runtime, "POST", "/api/rollback", b"{}")
        self.assertEqual(status_rb, 400)
        self.assertEqual(err_rb["error_code"], "VALIDATION_ERROR")


if __name__ == "__main__":
    unittest.main()
