"""Pure-stdlib ThreadingHTTPServer HTTP JSON API for news_vector_rollup."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from news_vector_rollup.cli import RollupRuntime
from news_vector_rollup.core.segment_db import RollupError, ValidationError
from news_vector_rollup.dual_index_search.contracts import DualSearchQuery

API_ROUTES: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and current watermark status"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API routes"},
    {"method": "GET", "path": "/api/journal", "summary": "Inspect generation journal and active segments"},
    {"method": "POST", "path": "/api/ingest", "summary": "Ingest breaking news batch as incremental segment"},
    {"method": "POST", "path": "/api/takedown", "summary": "Record immediate compliance takedown barrier"},
    {"method": "POST", "path": "/api/compact", "summary": "Compact active segments and purge taken-down items"},
    {"method": "POST", "path": "/api/rollback", "summary": "Roll back active generation with compliance receipt"},
    {"method": "POST", "path": "/api/query", "summary": "Execute BM25 + INT8 quantized cosine fused search"},
    {"method": "POST", "path": "/api/publish/batches", "summary": "Receipt-backed idempotent batch publish (same batch_id retries/resumes)"},
    {"method": "GET", "path": "/api/publish/receipt/{batch_id}", "summary": "Read back a publish receipt by batch id"},
    {"method": "GET", "path": "/api/publish/batches/{batch_id}", "summary": "Inspect batch state and per-item adjudication"},
    {"method": "POST", "path": "/api/publish/recover", "summary": "Recover/resume all non-terminal publish batches"},
    {"method": "POST", "path": "/api/publish/abort", "summary": "Conditionally roll back a non-terminal batch registration"},
]


def _parse_json_body(body_bytes: bytes) -> dict[str, Any]:
    if not body_bytes or not body_bytes.strip():
        return {}
    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"Invalid JSON request body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValidationError("Request body must be a JSON object")
    return parsed


def serve_request(
    runtime: RollupRuntime,
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
) -> tuple[int, dict[str, Any]]:
    """Pure request dispatcher used by both ThreadingHTTPServer and unit tests."""
    parsed_url = urlparse(raw_path)
    path = parsed_url.path.rstrip("/") or "/"
    query = parse_qs(parsed_url.query)
    verb = method.upper()

    try:
        if verb == "GET" and path == "/healthz":
            overview = runtime.journal.get_overview()
            return HTTPStatus.OK.value, {
                "status": "ok",
                "service": runtime.policy.service_name,
                "active_generation_id": overview.active_generation_id,
                "takedown_watermark": overview.takedown_watermark,
                "lock_version": overview.lock_version,
                "active_segment_count": len(overview.active_segment_ids),
            }

        if verb == "GET" and path == "/routes":
            return HTTPStatus.OK.value, {"routes": API_ROUTES}

        if verb == "GET" and path == "/api/journal":
            return HTTPStatus.OK.value, runtime.journal.get_overview().to_dict()

        if verb == "POST" and path == "/api/ingest":
            payload = _parse_json_body(body_bytes)
            articles = payload.get("articles")
            if not isinstance(articles, list):
                raise ValidationError("'articles' must be a list of breaking news objects")
            result = runtime.publish_batch(
                articles,
                segment_id=payload.get("segment_id"),
                strict_conflicts=bool(payload.get("strict_conflicts", False)),
                expected_lock_version=payload.get("expected_lock_version"),
                expected_watermark=payload.get("expected_watermark"),
            )
            return HTTPStatus.OK.value, result

        if verb == "POST" and path == "/api/takedown":
            payload = _parse_json_body(body_bytes)
            if "takedowns" in payload and isinstance(payload["takedowns"], list):
                records, snap = runtime.barrier.record_takedown_batch(payload["takedowns"])
                return HTTPStatus.OK.value, {
                    "records": [r.to_dict() for r in records],
                    "barrier": snap.to_dict(),
                }
            rec, snap = runtime.barrier.record_takedown(
                article_id=str(payload.get("article_id", "")),
                reason=str(payload.get("reason", "policy_violation")),
                operator_id=str(payload.get("operator_id", "api-operator")),
                severity=str(payload.get("severity", "P0")),
            )
            return HTTPStatus.OK.value, {
                "records": [rec.to_dict()],
                "barrier": snap.to_dict(),
            }

        if verb == "POST" and path == "/api/compact":
            payload = _parse_json_body(body_bytes)
            result = runtime.run_compaction(
                source_segment_ids=payload.get("source_segment_ids"),
                quant_mode=payload.get("quant_mode"),
                expected_lock_version=payload.get("expected_lock_version"),
                expected_watermark=payload.get("expected_watermark"),
            )
            return HTTPStatus.OK.value, result

        if verb == "POST" and path == "/api/rollback":
            payload = _parse_json_body(body_bytes)
            if "generation_id" not in payload:
                raise ValidationError("'generation_id' is required for rollback")
            receipt = runtime.journal.rollback_to_generation(
                target_generation_id=int(payload["generation_id"]),
                expected_lock_version=payload.get("expected_lock_version"),
                sanitize_with_compaction=bool(payload.get("sanitize_with_compaction", False)),
            )
            return HTTPStatus.OK.value, receipt.to_dict()

        if verb == "POST" and path == "/api/query":
            payload = _parse_json_body(body_bytes)
            query = DualSearchQuery.from_dict(payload)
            response = runtime.search.search(
                query,
                segment_ids=payload.get("segment_ids"),
            )
            return HTTPStatus.OK.value, response.to_dict()

        # ------------------------------------------------------- M8 batch gateway
        if verb == "POST" and path in (
            "/api/publish/batches", "/api/publish/batch", "/api/publish",
            "/api/publish-batch", "/api/batch/publish", "/api/batches/publish",
        ):
            payload = _parse_json_body(body_bytes)
            batch_id = payload.get("batch_id") or payload.get("id") or payload.get("batch")
            articles = payload.get("articles") or payload.get("records")
            if not isinstance(batch_id, str) or not batch_id.strip():
                raise ValidationError("'batch_id' must be a non-empty string")
            if not isinstance(articles, list):
                raise ValidationError("'articles' must be a list of breaking news objects")
            receipt = runtime.batch_publish.publish(
                batch_id.strip(),
                articles,
                strict_conflicts=bool(payload.get("strict_conflicts", False)),
            )
            return HTTPStatus.OK.value, receipt.to_dict()

        if verb == "GET" and path == "/api/publish/receipt":
            batch_id = (query.get("batch_id") or query.get("id") or [""])[0]
            if not batch_id:
                raise ValidationError("'batch_id' query parameter is required")
            return HTTPStatus.OK.value, runtime.batch_publish.get_receipt(batch_id).to_dict()

        if verb == "GET" and (
            path.startswith("/api/publish/receipt/")
            or path.startswith("/api/publish/receipts/")
            or path.startswith("/api/receipt/")
        ):
            prefix = next(
                p for p in (
                    "/api/publish/receipts/", "/api/publish/receipt/", "/api/receipt/",
                )
                if path.startswith(p)
            )
            batch_id = unquote(path[len(prefix):].strip("/"))
            return HTTPStatus.OK.value, runtime.batch_publish.get_receipt(batch_id).to_dict()

        if verb == "GET" and path.startswith("/api/publish/batches/"):
            batch_id = unquote(path[len("/api/publish/batches/"):].strip("/"))
            return HTTPStatus.OK.value, runtime.batch_publish.get_batch_status(batch_id)

        if verb == "POST" and path in (
            "/api/publish/recover", "/api/publish/recovery",
            "/api/batch/recover", "/api/batches/recover",
        ):
            payload = _parse_json_body(body_bytes)
            report = runtime.batch_publish.recover(batch_id=payload.get("batch_id"))
            return HTTPStatus.OK.value, report.to_dict()

        if verb == "POST" and path == "/api/publish/abort":
            payload = _parse_json_body(body_bytes)
            batch_id = payload.get("batch_id")
            if not isinstance(batch_id, str) or not batch_id.strip():
                raise ValidationError("'batch_id' is required for abort")
            receipt = runtime.batch_publish.abort_batch(
                batch_id.strip(),
                reason=str(payload.get("reason", "api_abort")),
            )
            return HTTPStatus.OK.value, receipt.to_dict()

        return HTTPStatus.NOT_FOUND.value, {
            "error_code": "NOT_FOUND",
            "message": f"No route registered for {verb} {path}",
        }
    except RollupError as exc:
        return exc.http_status, exc.to_dict()
    except (TypeError, ValueError) as exc:
        return HTTPStatus.BAD_REQUEST.value, {
            "error_code": "INVALID_INPUT",
            "message": str(exc),
        }


def create_server(
    runtime: RollupRuntime,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the provided RollupRuntime."""

    class RollupRequestHandler(BaseHTTPRequestHandler):
        server_version = "NewsVectorRollup/1.0"

        def _dispatch(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = serve_request(runtime, method, self.path, body)
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), RollupRequestHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the news_vector_rollup HTTP API server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", default=os.environ.get("ROLLUP_DB_PATH", "/tmp/news_vector_rollup.db"))
    parser.add_argument(
        "--snapshots",
        default=os.environ.get("ROLLUP_SNAPSHOT_DIR", "/tmp/news_vector_snapshots"),
    )
    parser.add_argument(
        "--receipts",
        default=os.environ.get("ROLLUP_RECEIPT_DIR"),
        help="Directory for atomic batch publish receipts (defaults next to the SQLite DB)",
    )
    args = parser.parse_args(argv)

    runtime = RollupRuntime(
        db_path=args.db,
        snapshot_dir=args.snapshots,
        receipt_dir=args.receipts,
    )
    server = create_server(runtime, host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
