"""Pure-stdlib INT8 symmetric & asymmetric vector quantizer with TRAP-36 guards."""

from __future__ import annotations

import math

from news_vector_rollup.quant_vector_bucket.contracts import QuantizedVectorRecord

INT8_MIN = -128
INT8_MAX = 127
SYM_QMAX = 127


def _clamp_int8(value: int, qmin: int = INT8_MIN, qmax: int = INT8_MAX) -> int:
    if value < qmin:
        return qmin
    if value > qmax:
        return qmax
    return value


def compute_l2_norm(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


def assign_coarse_bucket(vector: list[float]) -> str:
    """Deterministic sign-projection bucket key over first 3 coordinates."""
    if not vector:
        return "b_empty"
    if all(abs(v) <= 1e-12 for v in vector):
        return "b_zero"
    bits = []
    for v in vector[:3]:
        bits.append("1" if v >= 0.0 else "0")
    return "b_" + "".join(bits)


def quantize_vector_int8(
    article_id: str,
    version: int,
    vector: list[float],
    *,
    mode: str = "asymmetric",
    scale_floor: float = 1e-8,
    preserve_zero_point: bool = True,
) -> QuantizedVectorRecord:
    """TRAP-36: Quantize float vector to INT8 with zero-vector protection and exact 0.0 zero-point.

    - Guards against division-by-zero when vector is all-zero or constant (max == min)
      by applying a positive scale_floor and mapping zero vectors safely to q=zero_point.
    - In asymmetric mode with preserve_zero_point=True, nudges [vmin, vmax] to include 0.0
      and rounds zero_point to an exact int8 lattice point so dequantize(zero_point) == 0.0.
    """
    if not vector:
        raise ValueError("Cannot quantize empty embedding vector")
    if any(not math.isfinite(v) for v in vector):
        raise ValueError("Cannot quantize vector with NaN/Inf values")

    l2_norm = compute_l2_norm(vector)
    is_zero = l2_norm <= scale_floor
    bucket_id = assign_coarse_bucket(vector)

    if is_zero:
        return QuantizedVectorRecord(
            article_id=article_id,
            version=version,
            mode=mode,
            qvalues=[0 for _ in vector],
            scale=scale_floor,
            zero_point=0,
            l2_norm=0.0,
            is_zero_vector=True,
            bucket_id=bucket_id,
        )

    if mode == "symmetric":
        max_abs = max(abs(v) for v in vector)
        scale = max(max_abs / float(SYM_QMAX), scale_floor)
        qvals = [_clamp_int8(int(round(v / scale)), -SYM_QMAX, SYM_QMAX) for v in vector]
        return QuantizedVectorRecord(
            article_id=article_id,
            version=version,
            mode="symmetric",
            qvalues=qvals,
            scale=scale,
            zero_point=0,
            l2_norm=l2_norm,
            is_zero_vector=False,
            bucket_id=bucket_id,
        )

    if mode != "asymmetric":
        raise ValueError(f"Unsupported quantization mode: {mode!r}")

    vmin = min(vector)
    vmax = max(vector)
    if preserve_zero_point:
        # Ensure 0.0 lies within [vmin, vmax] so exact 0.0 maps to an exact integer zero_point
        vmin = min(vmin, 0.0)
        vmax = max(vmax, 0.0)

    span = vmax - vmin
    if span <= scale_floor:
        scale = scale_floor
        zero_point = 0
        qvals = [_clamp_int8(int(round(v / scale))) for v in vector]
        return QuantizedVectorRecord(
            article_id=article_id,
            version=version,
            mode="asymmetric",
            qvalues=qvals,
            scale=scale,
            zero_point=zero_point,
            l2_norm=l2_norm,
            is_zero_vector=False,
            bucket_id=bucket_id,
        )

    scale = max(span / float(INT8_MAX - INT8_MIN), scale_floor)
    raw_zp = INT8_MIN - (vmin / scale)
    zero_point = _clamp_int8(int(round(raw_zp)), INT8_MIN, INT8_MAX)
    qvals = [
        _clamp_int8(int(round(v / scale)) + zero_point, INT8_MIN, INT8_MAX)
        for v in vector
    ]
    return QuantizedVectorRecord(
        article_id=article_id,
        version=version,
        mode="asymmetric",
        qvalues=qvals,
        scale=scale,
        zero_point=zero_point,
        l2_norm=l2_norm,
        is_zero_vector=False,
        bucket_id=bucket_id,
    )


def dequantize_vector_int8(record: QuantizedVectorRecord) -> list[float]:
    """Reconstruct floating-point approximation from INT8 quantized representation."""
    if record.is_zero_vector:
        return [0.0 for _ in record.qvalues]
    return [(q - record.zero_point) * record.scale for q in record.qvalues]


def reconstruction_rmse(original: list[float], record: QuantizedVectorRecord) -> float:
    reconstructed = dequantize_vector_int8(record)
    if len(original) != len(reconstructed) or not original:
        return 0.0
    mse = sum((a - b) ** 2 for a, b in zip(original, reconstructed)) / len(original)
    return math.sqrt(mse)


def quantized_cosine_similarity(
    query_vector: list[float],
    record: QuantizedVectorRecord,
    *,
    norm_floor: float = 1e-8,
) -> float:
    """Compute finite cosine similarity between float query and INT8 quantized record."""
    if len(query_vector) != len(record.qvalues):
        raise ValueError(
            f"Query dim {len(query_vector)} != quantized record dim {len(record.qvalues)}"
        )
    if record.is_zero_vector or record.l2_norm <= norm_floor:
        return 0.0
    q_norm = compute_l2_norm(query_vector)
    if q_norm <= norm_floor:
        return 0.0

    recon = dequantize_vector_int8(record)
    r_norm = compute_l2_norm(recon)
    if r_norm <= norm_floor:
        return 0.0
    dot = sum(a * b for a, b in zip(query_vector, recon))
    cosine = dot / (q_norm * r_norm)
    return max(-1.0, min(1.0, cosine))
