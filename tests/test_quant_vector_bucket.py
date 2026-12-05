"""Unit tests for M3 quant_vector_bucket (including TRAP-36 zero-vector & zero-point guards)."""

from __future__ import annotations

import math
import unittest

from news_vector_rollup.breaking_stream_intake.contracts import NormalizedArticle
from news_vector_rollup.core.segment_db import ValidationError
from news_vector_rollup.quant_vector_bucket import QuantVectorBucketService


def _vec_article(article_id: str, embedding: list[float], version: int = 1) -> NormalizedArticle:
    return NormalizedArticle(
        article_id=article_id,
        version=version,
        title=article_id,
        body="body",
        channel="tech",
        publish_ts=1764820000.0,
        effective_from=1764820000.0,
        effective_to=1764906400.0,
        tokens=["tech"],
        embedding=embedding,
        hot_score=80.0,
        content_hash=f"h-{article_id}-v{version}",
    )


class TestQuantVectorBucket(unittest.TestCase):
    def setUp(self) -> None:
        self.asym = QuantVectorBucketService(dim=8, mode="asymmetric", scale_floor=1e-8, preserve_zero_point=True)
        self.sym = QuantVectorBucketService(dim=8, mode="symmetric", scale_floor=1e-8, preserve_zero_point=True)

    def test_trap36_zero_vector_scale_protection_and_finite_cosine(self) -> None:
        """TRAP-36: All-zero embedding must not divide by zero or emit NaN in quantization or cosine."""
        zero_vec = [0.0] * 8
        rec = self.asym.quantize_single("zero-doc", 1, zero_vec)
        self.assertTrue(rec.is_zero_vector)
        self.assertGreater(rec.scale, 0.0)
        self.assertEqual(rec.zero_point, 0)
        self.assertEqual(self.asym.dequantize_single(rec), [0.0] * 8)

        cos_to_nonzero = self.asym.score_record([0.5, 0.2, -0.3, 0.1, 0.4, -0.2, 0.6, 0.1], rec)
        cos_to_zero = self.asym.score_record(zero_vec, rec)
        self.assertEqual(cos_to_nonzero, 0.0)
        self.assertEqual(cos_to_zero, 0.0)

    def test_trap36_asymmetric_preserves_exact_zero_point_mapping(self) -> None:
        """TRAP-36: Asymmetric quantization with preserve_zero_point maps 0.0 exactly to 0.0."""
        vec = [0.0, 0.85, 0.42, 0.19, 0.0, 0.63, 0.11, 0.27]
        rec = self.asym.quantize_single("pos-with-zero", 1, vec)
        recon = self.asym.dequantize_single(rec)
        # Index 0 and 4 are exact 0.0 in input; quantized must equal zero_point and reconstruct to 0.0
        self.assertEqual(rec.qvalues[0], rec.zero_point)
        self.assertEqual(rec.qvalues[4], rec.zero_point)
        self.assertEqual(recon[0], 0.0)
        self.assertEqual(recon[4], 0.0)

    def test_asymmetric_and_symmetric_cosine_accuracy(self) -> None:
        v_a = [0.82, 0.41, -0.15, 0.28, 0.0, 0.64, -0.22, 0.35]
        v_b = [-0.35, 0.77, 0.68, -0.11, 0.52, 0.0, 0.44, -0.29]
        rec_a_asym = self.asym.quantize_single("a", 1, v_a)
        rec_b_asym = self.asym.quantize_single("b", 1, v_b)
        rec_a_sym = self.sym.quantize_single("a", 1, v_a)

        self.assertGreater(self.asym.score_record(v_a, rec_a_asym), 0.995)
        self.assertGreater(self.sym.score_record(v_a, rec_a_sym), 0.995)
        self.assertLess(self.asym.score_record(v_a, rec_b_asym), 0.4)

    def test_constant_nonzero_vector_does_not_overflow_or_nan(self) -> None:
        const_vec = [0.5] * 8
        rec = self.asym.quantize_single("const-doc", 1, const_vec)
        recon = self.asym.dequantize_single(rec)
        self.assertTrue(all(math.isfinite(x) for x in recon))
        self.assertGreater(self.asym.score_record(const_vec, rec), 0.99)

    def test_build_and_merge_segments_with_mode_requantization(self) -> None:
        s1, sum1 = self.asym.build_segment(
            "vseg-1",
            [
                _vec_article("a1", [0.8, 0.3, -0.1, 0.2, 0.0, 0.5, -0.2, 0.4]),
                _vec_article("a2", [0.0] * 8),
            ],
        )
        self.assertEqual(sum1.vector_count, 2)
        self.assertEqual(sum1.zero_vector_count, 1)

        merged, sum_m = self.sym.merge_segments(
            "vseg-merged",
            [s1],
            excluded_article_ids={"a2"},
            target_mode="symmetric",
        )
        self.assertEqual(sum_m.vector_count, 1)
        self.assertEqual(merged.mode, "symmetric")
        self.assertEqual(merged.records["a1"].mode, "symmetric")
        self.assertNotIn("a2", merged.records)

    def test_invalid_dim_or_mode_raises_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            QuantVectorBucketService(dim=8, mode="fp4")
        with self.assertRaises(ValidationError):
            self.asym.quantize_single("bad", 1, [0.1, 0.2, 0.3])


if __name__ == "__main__":
    unittest.main()
