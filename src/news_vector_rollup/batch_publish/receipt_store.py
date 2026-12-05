"""Atomic JSON receipt persistence with read-back and digest verification."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from news_vector_rollup.batch_publish.contracts import (
    PublishReceipt,
    ReceiptNotFoundError,
    safe_identifier,
)
from news_vector_rollup.core.segment_db import ValidationError


class ReceiptStore:
    """Writes ``{receipt_dir}/{safe_batch_id}.receipt.json`` atomically and reads it back."""

    def __init__(self, receipt_dir: str | Path) -> None:
        self.receipt_dir = Path(receipt_dir)
        self.receipt_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, batch_id: str) -> Path:
        return self.receipt_dir / f"{safe_identifier(batch_id)}.receipt.json"

    def write(self, receipt: PublishReceipt) -> Path:
        target = self.path_for(receipt.batch_id)
        payload = json.dumps(receipt.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{safe_identifier(receipt.batch_id)}.",
            suffix=".receipt.tmp",
            dir=str(self.receipt_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
            # fsync the directory so the rename is durable across crashes.
            try:
                dir_fd = os.open(str(self.receipt_dir), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target

    def read(self, batch_id: str, *, verify_digest: bool = True) -> PublishReceipt:
        path = self.path_for(batch_id)
        if not path.is_file():
            raise ReceiptNotFoundError(
                f"Publish receipt not found for batch {batch_id}",
                {"batch_id": batch_id, "receipt_path": str(path)},
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationError(
                f"Publish receipt unreadable for batch {batch_id}: {exc}",
                {"batch_id": batch_id, "receipt_path": str(path)},
            ) from exc
        receipt = PublishReceipt.from_dict(data)
        if verify_digest and not receipt.verify_digest():
            raise ValidationError(
                f"Publish receipt digest mismatch for batch {batch_id}",
                {
                    "batch_id": batch_id,
                    "expected_digest": receipt.receipt_digest,
                    "computed_digest": receipt.compute_digest(),
                },
            )
        return receipt

    def exists(self, batch_id: str) -> bool:
        return self.path_for(batch_id).is_file()
