"""Finite-sample block means for diagnostic waterfalls; never alter science data."""
from operator import index

import numpy as np

VERSION = "WATERFALL_BLOCK_MEAN_V1.0.0"


def _factor(value):
    value = index(value)
    if value < 1:
        raise ValueError("Waterfall block factors must be positive integers")
    return value


def block_mean(values, time_factor=1, frequency_factor=1):
    """Average each contiguous time/frequency block, keeping partial edge blocks.

    Input is (time, frequency[, polarization]). All finite samples contribute
    equally; NaN/Inf and masked-array entries do not. Empty blocks remain NaN.
    No science/fit mask is inferred. Sum/count reduction avoids weighting sparse
    rows equally with full rows. Float64 accumulation uses at most 32 input rows
    per temporary chunk, including when a requested block spans the entire TOD.
    """
    a = np.asanyarray(values)
    if a.ndim not in (2, 3) or not a.shape[0] or not a.shape[1]:
        raise ValueError("Expected nonempty (time, frequency[, polarization])")
    if a.dtype.kind not in "biuf":
        raise TypeError("Waterfall values must be real numeric samples")
    ts, fs = _factor(time_factor), _factor(frequency_factor)
    nt, nf = a.shape[:2]
    starts = np.arange(0, nf, fs)
    shape = ((nt + ts - 1) // ts, len(starts)) + a.shape[2:]
    result = np.full(shape, np.nan, dtype=np.float64)
    for row, first in enumerate(range(0, nt, ts)):
        total = np.zeros(shape[1:], dtype=np.float64)
        count = np.zeros(shape[1:], dtype=np.int64)
        end = min(first + ts, nt)
        for start in range(first, end, 32):
            part = np.ma.asarray(a[start:min(start + 32, end)], dtype=np.float64)
            data = np.ma.getdata(part)
            good = np.isfinite(data) & ~np.ma.getmaskarray(part)
            total += np.add.reduceat(np.where(good, data, 0).sum(axis=0), starts, axis=0)
            count += np.add.reduceat(good.sum(axis=0), starts, axis=0)
        np.divide(total, count, out=result[row], where=count > 0)
    return result


def block_edges(coordinates, factor=1):
    """Native sample-cell boundaries for pcolormesh, including a short last block."""
    x = np.asarray(coordinates, dtype=float)
    step = _factor(factor)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite coordinate axis")
    if x.size == 1:
        return np.array([x[0] - 0.5, x[0] + 0.5])
    delta = np.diff(x)
    if not (np.all(delta > 0) or np.all(delta < 0)):
        raise ValueError("Coordinate axis must be strictly monotonic")
    edges = np.r_[x[0] - delta[0]/2, x[:-1] + delta/2, x[-1] + delta[-1]/2]
    return edges[np.r_[np.arange(0, x.size, step), x.size]]


def mean_label(time_factor, frequency_factor):
    return f"mean {_factor(time_factor)} time x {_factor(frequency_factor)} freq"
