"""Participant-resampling primitives shared by the independently cacheable tasks."""
import json
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from .files import write_json
from anatractpy.io import read_json

import numpy as np


def threshold_count(n, threshold):
    return int((Decimal(n) * Decimal(str(threshold))).to_integral_value(rounding=ROUND_CEILING))


def threshold_label(threshold):
    return format(Decimal(str(threshold)).normalize(), 'f')


def variants(value):
    if value == "both":
        return ("stratified", "geometric")
    methods = value.split(",")
    if not methods or not set(methods) <= {"stratified", "geometric"} or len(set(methods)) != len(methods):
        raise ValueError(f"Unknown or duplicate variants: {value}")
    return tuple(methods)


def thresholds(value):
    values = tuple(sorted(Decimal(t) for t in value.split(",")))
    if not values or not all(0 < t <= 1 for t in values) or len(set(values)) != len(values):
        raise ValueError(f"Presence thresholds must be distinct and in (0,1]: {value}")
    return tuple(threshold_label(t) for t in values)


def draw_weights(n, seed, draws):
    if n < 1 or draws < 1:
        raise ValueError("Positive participant and draw counts are required")
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(np.int32)


def draw_weight_block(n, seed, first, length):
    if first < 1 or n < 1 or length < 1:
        raise ValueError("Positive participant count, first draw and block length required")
    rng = np.random.default_rng(seed)
    probabilities = np.full(n, 1 / n)
    for _ in range(first - 1):
        rng.multinomial(n, probabilities)
    return rng.multinomial(n, probabilities, size=length).astype(np.int32)


def reconstruction_weights(n, seed, replicate):
    # The same sequential RNG stream as the validated implementation. Advance without
    # materialising previous replicate geometry or an R x N matrix in each job.
    rng = np.random.default_rng(seed + 201)
    if n < 1 or replicate < 1:
        raise ValueError("Positive participant count and one-based replicate required")
    p = np.full(n, 1 / n)
    for _ in range(replicate):
        draw = rng.multinomial(n, p)
    return draw


def load_presence(normative, variant):
    matrix = np.load(normative / variant / "presence.npy", mmap_mode="r", allow_pickle=False)
    if matrix.ndim != 2 or matrix.dtype not in (np.bool_, np.uint8):
        raise ValueError(f"Expected a binary participant by streamline matrix: {variant}")
    # Check the values as well as the dtype, without materializing a full copy.
    if matrix.dtype == np.uint8:
        for i in range(matrix.shape[0]):
            for j in range(0, matrix.shape[1], 1 << 20):
                if np.any(matrix[i, j:j + (1 << 20)] > 1):
                    raise ValueError(f"Non-binary presence values: {variant}")
    return matrix


def percentiles(values, levels):
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return np.quantile(finite, levels).tolist() if finite.size else [None] * len(levels)
