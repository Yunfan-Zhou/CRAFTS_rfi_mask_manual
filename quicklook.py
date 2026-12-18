"""First-pass RFI inspection on calibrated native TOD. Run as python quicklook.py."""
from __future__ import annotations

import argparse
from datetime import date
import hashlib
import json
import sys
import warnings
from pathlib import Path

import astropy
import numpy as np
from astropy.io import fits

from manual_rfi_mask_io import load_manual_rfi_mask
import crafts_tod_mask as tod
import waterfall_display as wf

VERSION = "1.0.0"
CONFIG = "1.0.0"
BLOCK = (8, 32)


def identity(path):
    with path.open("rb") as stream:
        # The native editor also runs under Python 3.10.
        if hasattr(hashlib, "file_digest"):
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
            digest = sha.hexdigest()
    st = path.stat()
    return dict(path=str(path.resolve()), bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=digest)


def groups(root):
    # Never merge other breaks, stages or nested campaigns into this stripe.
    rows = {}
    for path in sorted(root.glob("*_T.fits")):
        item = tod.parse_tod_filename(path)
        if item is not None:
            rows.setdefault((item.scan_name, item.window, item.serial), []).append(item)
    if len({k[:2] for k in rows}) != 1:
        raise ValueError("Expected one calibrated scan and window")
    return [tod.TodGroup(scan, serial, win, "_T", tuple(files))
            for (scan, win, serial), files in sorted(rows.items())]


def checked_inputs(group, manual, auto):
    if group.beams != tod.EXPECTED_BEAMS:
        raise ValueError(f"{group.key} requires exactly M01-M19")
    doc = tod.mask_path(manual, group)
    if not tod.mask_is_done(doc):
        raise ValueError(f"Incomplete manual review: {doc}")
    yield doc
    for item in group.files:
        yield item.path
        yield tod.beam_mask_path(manual, item)
        yield from tod.expected_auto_mask_paths(item.path, auto).values()


def accumulate(total, count, data, bad):
    """Combine native beam pixels before any display reduction."""
    valid = np.isfinite(data)
    valid[bad] = False
    np.add(total, data, out=total, where=valid)
    count += valid


STAGE_SUFFIX = {"t": "", "swr": "_swr", "bpr": "_swr_bpr"}


def stage_path(path, stage):
    return path.with_name(path.stem + STAGE_SUFFIX[stage] + path.suffix)


def average(group, manual, auto, inspect=None, *, stage="t"):
    """Stream one beam at a time. Optional read-only observer sees each native beam."""
    paths = list(checked_inputs(group, manual, auto))
    if stage != "t":
        paths.extend(stage_path(item.path, stage) for item in group.files)
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    freq, time, shape = tod.validate_group(group, allow_short_tail=True)
    total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.uint8)
    masked = np.zeros(2, dtype=np.int64)
    samples = 0
    sources = [identity(paths[0])]
    for item in group.files:
        f, t, dims, (_, _, hdu) = tod._read_axes(item.path)
        tod.require_time_prefix(t, time)
        if not np.array_equal(f, freq) or dims != (len(t), len(f), 2):
            raise ValueError(f"Incompatible native TOD: {item.path}")
        layers, files, _ = tod.load_auto_mask_layers(item.path, auto, f, t, dims, require_all=True)
        mp = tod.beam_mask_path(manual, item)
        bad, info = load_manual_rfi_mask(mp, item.path, f, t, dims)
        for layer in layers.values():
            bad |= layer
        del layers, layer
        samples += len(t) * len(f)
        masked += [np.count_nonzero(bad[..., p]) for p in range(2)]
        # Always use the T masks above. Never consume stage ratings or fit masks.
        source = stage_path(item.path, stage)
        if stage != "t":
            other_f, other_t, other_shape, (_, _, hdu) = tod._read_axes(source)
            if (other_shape != dims or not np.array_equal(other_f, f)
                    or not np.array_equal(other_t, t)):
                raise ValueError(f"Stage grid differs from T: {source}")
        with fits.open(source, memmap=True) as hd:
            if stage != "t" and hd[hdu].header.get("BUNIT", "").strip().lower() != "k":
                raise ValueError(f"Expected calibrated Kelvin data: {source}")
            data = hd[hdu].data
            if inspect is not None:
                inspect(item.beam, f, data, bad)
            for start in range(0, len(t), 64):
                sl = slice(start, start + min(64, len(t) - start))
                accumulate(total[sl], count[sl], data[sl], bad[sl])
            del data
        sources.append(dict(beam=item.beam, records=len(t), T=identity(item.path),
                            manual=identity(mp), review_sha256=info["source_json_sha256"],
                            **{name: identity(Path(p)) for name, p in files.items()}))
        if stage != "t":
            sources[-1]["stage"] = identity(source)
        del bad
        print(group.serial, item.beam, flush=True)
    if before != [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]:
        raise RuntimeError("Inputs changed during processing")
    total[count == 0] = np.nan
    np.divide(total, count, out=total, where=count > 0)
    stats = dict(nfile=group.serial, scan=group.scan_name, window=group.window,
                 shape=shape, samples_per_pol=samples, masked=masked.tolist(),
                 coverage=[np.bincount(count[..., j].ravel(), minlength=20).tolist() for j in range(2)])
    return freq, total, count, stats, sources


def extract(group, manual, auto, out, inspect=None, *, stages=()):
    freq, mean, count, stats, sources = average(group, manual, auto, inspect)
    if inspect is not None:
        inspect("Mean", freq, mean, count == 0)
    out.mkdir(exist_ok=False, parents=True)
    np.savez(out / "display.npz", freq=freq, values=wf.block_mean(mean, *BLOCK).astype("f4"))
    record = dict(algorithm=VERSION, config=CONFIG, reduction=wf.VERSION, block=BLOCK,
                  stats=stats, sources=sources, display=identity(out / "display.npz"),
                  python=sys.version, numpy=np.__version__, astropy=astropy.__version__,
                  command=sys.argv, module=identity(Path(__file__)))
    record["checked"] = date.today().isoformat()
    del mean, count
    for stage in stages:
        # Process one stage at a time so peak memory stays near one native grid.
        axis, mean, count, other, inputs = average(group, manual, auto, stage=stage)
        products = [entry.pop("stage") for entry in inputs[1:]]
        if (not np.array_equal(axis, freq) or sources != inputs or
                any(other[k] != stats[k] for k in stats if k != "coverage")):
            raise ValueError(f"T inputs or RFI masks changed in {group.serial}")
        target = out / f"{stage}.npz"
        np.savez(target, freq=axis, values=wf.block_mean(mean, *BLOCK).astype("f4"))
        record.setdefault("stages", {})[stage] = dict(
            display=identity(target), sources=products, coverage=other["coverage"])
        del mean, count
    (out / "record.json").write_text(json.dumps(record, indent=2) + "\n")


POLS = ("XX", "YY")


def read_page(root, serials):
    panels = []
    for serial in serials:
        directory = root / "records" / serial
        doc = json.loads((directory / "record.json").read_text())
        stat = doc["stats"]
        display = directory / "display.npz"
        if (doc["algorithm"] != VERSION or doc["config"] != CONFIG
                or doc["reduction"] != wf.VERSION or tuple(doc["block"]) != BLOCK
                or stat["nfile"] != serial or identity(display)["sha256"] != doc["display"]["sha256"]):
            raise ValueError(f"Wrong or stale quicklook record: {directory}")
        with np.load(display, allow_pickle=False) as data:
            freq, values = data["freq"], data["values"]
        nt, nf, npol = stat["shape"]
        expected = tuple((n + b - 1) // b for n, b in zip((nt, nf), BLOCK))
        if len(freq) != nf or npol != 2 or values.shape != (*expected, 2):
            raise ValueError(f"Grid shape mismatch in {serial}")
        if panels and (not np.array_equal(reference, freq) or
                       any(stat[k] != panels[0][0][k] for k in ("scan", "window"))):
            raise ValueError("Cannot combine different stripes, windows or grids")
        reference = freq
        panels.append((stat, values))
    return reference, panels


def contrast_page(panels):
    """Remove per-file time medians from display bins, sharing limits across XX/YY."""
    result = []
    for stat, values in panels:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            median = np.nanmedian(values, axis=0)
        result.append((stat, values - median))
    # Use the wider envelope, with limits rounded outwards in 0.05 K steps.
    percentiles = []
    for j, pol in enumerate(POLS):
        pool = np.concatenate([x[..., j].ravel() for _, x in result])
        pool = pool[np.isfinite(pool)]
        if not pool.size:
            raise ValueError(f"No finite data for {pol}")
        percentiles.append(np.percentile(pool, [2, 98]))
    lo, hi = np.min(percentiles, axis=0)[0], np.max(percentiles, axis=0)[1]
    bounds = (float(np.floor(lo * 20) / 20), float(np.ceil(hi * 20) / 20))
    return result, bounds if bounds[0] < bounds[1] else (-.05, .05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stripe", type=Path, help="directory with calibrated T and automatic products")
    parser.add_argument("manual", type=Path, help="directory with reviewed T JSON and NPZ")
    parser.add_argument("output", type=Path)
    parser.add_argument("--one-channel", type=Path)
    parser.add_argument("--sat1380", type=Path)
    parser.add_argument("--nfile", nargs="+", help="optional four-digit serials")
    parser.add_argument("--stages", nargs="+", choices=("swr", "bpr"), default=[],
                        help="Also read matching *_T_swr or *_T_swr_bpr FITS with the T RFI masks")
    args = parser.parse_args()
    if len(set(args.stages)) != len(args.stages):
        parser.error("Duplicate stage")
    auto = tod.AutoMaskDirectories(args.one_channel, args.sat1380)
    selected = [g for g in groups(args.stripe) if not args.nfile or g.serial in args.nfile]
    if not selected or (args.nfile and len(selected) != len(args.nfile)):
        parser.error("Missing or duplicate nfile")
    for g in selected:
        for stage in args.stages:
            for item in g.files:
                source = stage_path(item.path, stage)
                if not source.is_file():
                    raise FileNotFoundError(source)
        for path in checked_inputs(g, args.manual, auto):
            if not path.is_file():
                raise FileNotFoundError(path)
    for g in selected:
        extract(g, args.manual, auto, args.output / "records" / g.serial, stages=args.stages)


if __name__ == "__main__":
    main()
