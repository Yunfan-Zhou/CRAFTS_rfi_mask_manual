"""Display-only filters. Windows are in native samples, independent of zoom."""
from __future__ import annotations

import numpy as np


def settings(params):
    method = params.get("smooth", "off")
    if method == "off":
        return None
    if method not in ("gaussian", "boxcar", "median"):
        raise ValueError("Unknown smoothing method")
    widths = (int(params["smooth_f"]), int(params["smooth_t"]))
    if any(w < 1 or w > 31 or not w % 2 for w in widths):
        raise ValueError("Widths must be odd integers from 1 to 31")
    return (method, *widths) if widths != (1, 1) else None


def kernel(method, width):
    if width == 1 or method != "gaussian":
        return np.ones(width, dtype=np.float32)
    sigma = width / np.sqrt(8 * np.log(2))
    radius = int(np.ceil(4 * sigma))
    return np.exp(-.5 * (np.arange(-radius, radius+1) / sigma)**2).astype(np.float32)


def _reduce(block, indices, weights, median):
    """Only materialize windows for pixels that will reach the screen."""
    if len(weights) == 1:
        return block[:, indices]
    windows = np.lib.stride_tricks.sliding_window_view(block, len(weights), axis=1)
    values = windows[:, indices, :]
    if not median:
        return np.einsum("ijk,k->ij", values, weights)
    n = np.isfinite(values).sum(axis=2)
    values.sort(axis=2)
    lo = np.take_along_axis(values, ((n-1)//2)[...,None], axis=2)
    hi = np.take_along_axis(values, (n//2)[...,None], axis=2)
    return ((lo + hi) * .5)[:,:,0]


def sample(values, masks, yi, xi, config):
    """Evaluate native windows including offscreen neighbors, in bounded strips.

    Gaussian/boxcar use the full 2-D valid weight, not averages of averages.
    Median runs along frequency then time. Invalid centers always stay missing.
    """
    method, f, t = config
    kx, ky = kernel(method, f), kernel(method, t)
    rx, ry = len(kx)//2, len(ky)//2
    median = method == "median"
    masks = [m for m in masks if m is not None]
    out = np.empty((len(yi),len(xi)), dtype=np.float32)
    # Limit temporary neighborhoods even for highly decimated time axes.
    xlo = max(0, int(xi[0])-rx)
    xhi = min(values.shape[1], int(xi[-1])+rx+1)
    x = xi - xlo
    for start in range(0,len(yi),32):
        ys = yi[start:start+32]
        if ry:
            rows = np.unique((ys[:,None]+np.arange(-ry,ry+1)).ravel())
            rows = rows[(rows>=0)&(rows<len(values))]
            y = np.searchsorted(rows,ys)
        else:
            rows, y = ys, np.arange(len(ys))
        # Each selected y has its entire window present, even for disjoint strips.
        num = np.empty((len(rows),len(x)),np.float32)
        den = None if median else np.empty_like(num)
        centers = np.empty_like(num,dtype=bool)
        for i in range(0,len(rows),32):
            chunk = rows[i:i+32]
            block = values[chunk,xlo:xhi].astype(np.float32,copy=False)
            valid = np.isfinite(block)
            for mask in masks:
                valid &= ~mask[chunk,xlo:xhi]
            centers[i:i+len(chunk)] = valid[:,x]
            fill = np.nan if median else 0.
            a = np.where(valid,block,fill)
            if rx:
                a = np.pad(a,((0,0),(rx,rx)),constant_values=fill)
            num[i:i+len(chunk)] = _reduce(a,x,kx,median)
            if not median:
                count = np.pad(valid,((0,0),(rx,rx))) if rx else valid
                den[i:i+len(chunk)] = _reduce(count,x,kx,False)
        if ry:
            if median:
                num[~centers] = np.nan
            pad = ((ry,ry),(0,0))
            num = _reduce(np.pad(num,pad,constant_values=fill).T,y,ky,median).T
            if not median:
                den = _reduce(np.pad(den,pad).T,y,ky,False).T
        if not median:
            np.divide(num,den,out=num,where=den>0)
        num[~centers[y]] = np.nan
        out[start:start+len(ys)] = num
    return out
