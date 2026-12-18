"""Read-only CRAFTS TOD inspection. All requests describe a complete, tab-local view."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from copy import copy
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import re

from astropy.io import fits
import numpy as np
from PIL import Image
import tornado.web


STAGES = (("BR2VER", "BR2"), ("DPLVERS", "Doppler"), ("BLVER", "BR"),
          ("BPRVER", "BPR"), ("BPRVERS", "BPR"), ("SWRVER", "SWR"), ("CALVERS", "T"))
MASKS = ("DPLMASK", "DPLFITMASK", "DPLREASON")
BASE = {1: "OneChannel", 2: "SAT1380", 4: "人工 RFI", 8: "SWR 拟合",
        16: "BPR 参考", 32: "拟合质量"}
REASONS = {
    "CRAFTS_REASON_V1": {1: "OneChannel", 2: "SAT1380", 4: "BPR 参考", 8: "非有限输入",
                         16: "无频率覆盖", 32: "拟合质量", 64: "人工 RFI", 128: "SWR 拟合"},
    "CRAFTS_REASON_V2": {**BASE, 64: "无频率覆盖", 128: "非有限输入"},
    "CRAFTS_REASON_V3": {**BASE, 64: "连续谱区域（仅标记）", 128: "无频率覆盖", 256: "非有限输入"},
}


def layers(p):
    """Canonical names, not bit positions, travel between schema versions."""
    result = {}
    if "DPLMASK" in p.masks:
        result["科学掩膜（全部）"] = ("DPLMASK", -1)
    if "DPLREASON" in p.masks:
        for bit, name in REASONS.get(p.schema, {}).items():
            result[name] = ("DPLREASON", bit)
    if "DPLFITMASK" in p.masks:
        result["自动 H I 保护"] = ("DPLFITMASK", 1)
        result["外部拟合排除"] = ("DPLFITMASK", 2)
    return result


def layer_bits(p, selected):
    bits = {}
    for name, (hdu, bit) in layers(p).items():
        if name in selected:
            bits[hdu] = bits.get(hdu, 0) | bit
    return bits


def layer_counts(p, pol, box):
    x0, x1, y0, y1 = box
    rules = layers(p)
    counts = {name: 0 for name in rules}
    for start in range(y0, y1, 32):
        sl = (slice(start, min(start+32, y1)), slice(x0+p.offset, x1+p.offset), pol)
        for hdu in p.masks:
            flags = scaled(p.h[hdu], sl).astype(np.int64)
            for name, (source, bit) in rules.items():
                if hdu == source:
                    counts[name] += int(np.count_nonzero(flags & bit))
    return counts


def read_layered(p, rows, lo, hi, pol, rule):
    science, apply, show = rule
    data = p.read(rows, lo, hi, pol, science)
    exclude, highlight = layer_bits(p, apply), layer_bits(p, show)
    flags = np.zeros(data.shape, dtype=bool) if show else None
    for hdu in exclude.keys() | highlight.keys():
        sl = (rows, slice(lo+p.offset, hi+p.offset), pol)
        bits = scaled(p.h[hdu], sl).astype(np.int64)
        if hdu in exclude:
            data[(bits & exclude[hdu]) != 0] = np.nan
        if hdu in highlight:
            flags |= (bits & highlight[hdu]) != 0
    return data, flags


def scaled(hdu, index):
    # Use bounded slices even for unsigned DPLREASON with FITS BZERO=32768.
    a = np.array(hdu.data[index], dtype=np.float64, copy=True)
    scale, zero = hdu.header.get("BSCALE", 1), hdu.header.get("BZERO", 0)
    if scale != 1:
        a *= scale
    if zero != 0:
        a += zero
    return a


def axis(hdu, units):
    unit = str(hdu.header.get("BUNIT", "")).strip().lower()
    if unit not in units or len(hdu.shape) != 1 or not 1 <= hdu.shape[0] <= 200000:
        raise ValueError(f"{hdu.name} 轴长度或单位不支持 ({unit})")
    a = scaled(hdu, slice(None)) * units[unit]
    if not np.isfinite(a).all() or not (np.diff(a) > 0).all():
        raise ValueError(f"{hdu.name} 需要有限、严格升序的坐标")
    return a


class Product:
    def __init__(self, path, stack):
        self.path = path
        self.h = h = stack.enter_context(fits.open(
            path, mode="readonly", memmap=True, do_not_scale_image_data=True))
        names = [x.name.upper() for x in h]
        for name in ("FREQ", "MJD", "FLUX", *MASKS):
            if names.count(name) > 1 or (name not in MASKS and name not in names):
                raise ValueError(f"{path.name} 需要唯一的 {name} HDU")
        self.freq = axis(h["FREQ"], {"mhz": 1, "hz": 1e-6, "khz": .001, "ghz": 1000})
        self.time = axis(h["MJD"], {"d": 1, "day": 1, "days": 1, "": 1})
        if len(self.freq) > 2:
            delta = np.diff(self.freq)
            if not np.allclose(delta, delta.mean(), rtol=.001, atol=1e-9):
                raise ValueError("非均匀频率轴暂不支持线性显示")
        shape = h["FLUX"].shape
        if (shape != (len(self.time), len(self.freq), 2) or np.prod(shape) > 300_000_000
                or h["FLUX"].header.get("BITPIX") not in (-32, -64)):
            raise ValueError(f"需要双偏振 FLUX (record, channel, 2)，当前为 {shape}")
        self.masks = [m for m in MASKS if m in h]
        if any(h[m].shape != shape for m in self.masks):
            raise ValueError("内嵌 mask 与 FLUX 形状不一致")
        hdr = h[0].header
        self.stage, self.version = next(((label, str(hdr[k])) for k, label in STAGES if hdr.get(k)),
                                        ("未声明", ""))
        self.frame = str(hdr.get("SPECSYS", h["FLUX"].header.get("SPECSYS", ""))).strip().upper()
        self.unit = str(h["FLUX"].header.get("BUNIT", "")).strip()
        self.schema = str(h["DPLREASON"].header.get("RSNVER", hdr.get("RSNVER", ""))) if "DPLREASON" in h else ""
        if self.schema and hdr.get("RSNVER", self.schema) != self.schema:
            raise ValueError("DPLREASON 与主头的版本不一致")
        tag = re.match(r"(.+?-M\d{2}_W_\d+)_", path.name, re.I)
        self.identity = tag.group(1) if tag else ""
        self.beam = str(hdr.get("BEAM", hdr.get("DPLBEAM", "")))
        self.subband = str(hdr.get("SUBBAND", ""))
        self.offset = 0

    def info(self):
        return dict(path=str(self.path), stage=self.stage, version=self.version, unit=self.unit,
                    frame=self.frame, masks=self.masks, schema=self.schema, subband=self.subband,
                    offset=self.offset, shape=self.h["FLUX"].shape)

    def pixel(self, x, y, pol):
        pos = (y, x + self.offset, pol)
        v = float(scaled(self.h["FLUX"], pos))
        flags = {m: int(scaled(self.h[m], pos)) for m in self.masks}
        bits = flags.get("DPLREASON", 0)
        names = REASONS.get(self.schema, {})
        reasons = [name for bit, name in names.items() if bits & bit]
        if bits & ~sum(names):
            reasons.append(f"未解码 {bits & ~sum(names)}")
        return dict(value=v if np.isfinite(v) else None, flags=flags, reasons=reasons, channel=pos[1])

    def read(self, rows, lo, hi, pol, mask):
        sl = (rows, slice(lo + self.offset, hi + self.offset), pol)
        data = scaled(self.h["FLUX"], sl)
        if mask and "DPLMASK" in self.masks:
            data[scaled(self.h["DPLMASK"], sl) != 0] = np.nan
        return data


def align(products, difference):
    a = products[0]
    if len(products) == 1:
        if difference:
            raise ValueError("差值需要两个文件")
        return a.freq
    b = products[1]
    if (a.identity and b.identity and a.identity != b.identity) or (a.beam and b.beam and a.beam != b.beam):
        raise ValueError("观测、beam 或 nfile 不一致，请选择同一组数据")
    if not np.array_equal(a.time, b.time):
        raise ValueError("MJD 不一致，无法逐 record 对齐")
    if a.frame != b.frame or (not a.frame and any(
            p.stage in ("Doppler", "BR2") or p.masks for p in products)):
        raise ValueError("频率参考系不同或一方未声明，不能联动。请分别查看原生与 LSRK 产品")
    if a.unit != b.unit:
        raise ValueError("FLUX 单位不同，无法叠加")
    start = max(a.freq[0], b.freq[0])
    for p in products:
        p.offset = int(np.searchsorted(p.freq, start))
    n = min(len(p.freq) - p.offset for p in products)
    grid = a.freq[a.offset:a.offset+n]
    if not n or not np.array_equal(grid, b.freq[b.offset:b.offset+n]):
        raise ValueError("无完全对齐的重叠频率网格，未进行插值")
    if difference and not (a.unit and a.frame and a.identity and a.identity == b.identity):
        raise ValueError("差值需要已声明的单位、参考系以及一致的观测文件标识")
    return grid


def average(sums, counts):
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)


def numbers(values):
    return [float(x) if np.isfinite(x) else None for x in values]


def bounds(box, nx, ny):
    if box is None:
        return 0, nx, 0, ny
    x0, x1, y0, y1 = map(int, box)
    if not (0 <= x0 < x1 <= nx and 0 <= y0 < y1 <= ny):
        raise ValueError("选区超出共同范围")
    return x0, x1, y0, y1


def summarize(products, pol, box, mask, image):
    """Streaming native means. Difference uses the intersection of valid samples."""
    x0, x1, y0, y1 = box
    nx, ny = x1 - x0, y1 - y0
    sums, counts = np.zeros(nx), np.zeros(nx, dtype=np.int64)
    profile = np.zeros(ny)
    show = mask[2] if isinstance(mask, tuple) else ()
    marked = 0
    if image:
        w, h = min(nx, 1500), min(ny, 410)
        edges = np.arange(w) * nx // w
        rows = np.arange(ny) * h // ny
        pixels, weights = np.zeros((h, w)), np.zeros((h, w), dtype=np.int64)
        if show:
            overlay = np.zeros((h, w), dtype=bool)
    step = min(32, max(1, 524288 // nx))
    for i in range(0, ny, step):
        j = min(ny, i + step)
        sl = slice(y0+i, y0+j)
        for n, product in enumerate(products):
            if isinstance(mask, tuple):
                values, flags = read_layered(product, sl, x0, x1, pol, mask)
            else:
                values, flags = product.read(sl, x0, x1, pol, mask), None
            if n == 0:
                data, hits = values, flags
            else:
                data -= values
                if show:
                    hits |= flags
        if show:
            marked += int(hits.sum())
            if image:
                blocks = np.logical_or.reduceat(hits, edges, axis=1)
                for k, row in enumerate(rows[i:j]):
                    overlay[row] |= blocks[k]
        valid = np.isfinite(data)
        data[~valid] = 0
        sums += data.sum(0)
        counts += valid.sum(0)
        profile[i:j] = average(data.sum(1), valid.sum(1))
        if image:
            xsum = np.add.reduceat(data, edges, axis=1)
            xcount = np.add.reduceat(valid, edges, axis=1, dtype=np.int64)
            for k, row in enumerate(rows[i:j]):
                pixels[row] += xsum[k]
                weights[row] += xcount[k]
    result = dict(spectrum=numbers(average(sums, counts)), profile=numbers(profile),
                  valid=int(counts.sum()), total=nx*ny)
    if show:
        result["marked"] = marked
        if image:
            result["overlay"] = overlay
    if image:
        grid = average(pixels, weights)
        finite = grid[np.isfinite(grid)]
        low, high = np.percentile(finite, [1, 99]) if finite.size else (0., 1.)
        if low >= high:
            low, high = low - .001, high + .001
        result.update(grid=grid, limits=[float(low), float(high)])
        result["mean"] = float(sums.sum()/counts.sum()) if counts.sum() else 0.
    return result


def colorize(panel, lut, limits):
    data = panel.pop("grid")
    low, high = map(float, limits or panel["limits"])
    if not np.isfinite([low, high]).all() or low >= high:
        raise ValueError("色阶下限必须小于上限")
    panel["limits"] = [low, high]
    missing = ~np.isfinite(data)
    # Keep the cached grid untouched. Deduplicate identical RGB entries so
    # the missing-data grey fits without sacrificing a viridis colour.
    indices = np.clip((np.where(missing, low, data)-low)*255/(high-low), 0, 255).astype(np.uint8)
    palette, codes = np.unique(lut, axis=0, return_inverse=True)
    grey = (108, 116, 126)
    if len(palette) < 256 or not missing.any():
        pixels = codes.reshape(-1).astype(np.uint8)[indices]
        if missing.any():
            pixels[missing] = len(palette)
            palette = np.vstack((palette, grey)).astype(np.uint8)
        image = Image.fromarray(pixels[::-1])
        image.putpalette(palette.tobytes())
    else:
        rgb = lut[indices]
        rgb[missing] = grey
        image = Image.fromarray(rgb[::-1])
    buf = BytesIO()
    image.save(buf, format="PNG", compress_level=1)
    panel["image"] = base64.b64encode(buf.getvalue()).decode("ascii")
    if "overlay" in panel:
        buf = BytesIO()
        Image.fromarray(panel.pop("overlay")[::-1]).save(buf, format="PNG")
        panel["overlay"] = base64.b64encode(buf.getvalue()).decode("ascii")


def revision(products):
    return hashlib.sha256(json.dumps([p.file_key for p in products]).encode()).hexdigest()


def export_region(products, series, freq, time, box, mask, args):
    """Bounded native samples for a browser download, never a server-side path."""
    if args.get("revision") != revision(products):
        raise ValueError("源文件已变化，请刷新后重新选区")
    x0, x1, y0, y1 = box
    result = dict(freq=freq[x0:x1].tolist(), mjd=time[y0:y1].tolist())
    if args.get("samples"):
        if (x1-x0)*(y1-y0) > 32768:
            raise ValueError("单次导出读取需在 32768 个像素内")
        result["panels"] = []
        for ps, pol in series[:2]:
            p = ps[0]
            sl = (slice(y0,y1), slice(x0+p.offset,x1+p.offset), pol)
            raw = scaled(p.h["FLUX"], sl)
            flags = {m: scaled(p.h[m], sl).astype(np.int64).ravel().tolist() for m in p.masks}
            valid = np.isfinite(raw)
            if mask is True or (isinstance(mask, tuple) and mask[0]):
                if "DPLMASK" in flags:
                    valid &= np.asarray(flags["DPLMASK"]).reshape(raw.shape) == 0
            if isinstance(mask, tuple):
                for hdu, bits in layer_bits(p, mask[1]).items():
                    valid &= (np.asarray(flags[hdu]).reshape(raw.shape) & bits) == 0
            result["panels"].append(dict(raw=numbers(raw.ravel()), valid=valid.ravel().tolist(), flags=flags))
    return result


class Inspector:
    def __init__(self, roots, initial, lut):
        self.roots = [p.resolve(strict=True) for p in roots]
        if not self.roots or not all(p.is_dir() for p in self.roots):
            raise ValueError("--tod-root 需要有效目录")
        self.initial = [str(self.checked(p)) for p in initial]
        self.lut = lut
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tod-view")
        # Accessed exclusively from the single viewer worker.
        self.open_files = OrderedDict()
        self.summaries = OrderedDict()

    def product(self, path, stack):
        path = self.checked(path)
        st = path.stat()
        key = (str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if st.st_size > 512 * 1024**2:
            p = Product(path, stack)
        else:
            if key not in self.open_files:
                with ExitStack() as owner:
                    p = Product(path, owner)
                    self.open_files[key] = (p, owner.pop_all())
                if len(self.open_files) > 2:
                    _, (_, old) = self.open_files.popitem(last=False)
                    old.close()
            self.open_files.move_to_end(key)
            # align() assigns offsets for this pair only.
            p = copy(self.open_files[key][0])
        p.file_key = key
        return p

    def summary(self, products, pol, box, mask, image):
        key = (tuple((p.file_key, p.offset) for p in products), pol, box, mask)
        cache = self.summaries
        if key not in cache or (image and "grid" not in cache[key]):
            cache[key] = summarize(products, pol, box, mask, image)
            if len(cache) > 8:
                cache.popitem(last=False)
        cache.move_to_end(key)
        panel = cache[key].copy()
        if not image:
            panel.pop("grid", None)
            panel.pop("limits", None)
            panel.pop("mean", None)
            panel.pop("overlay", None)
        return panel

    def stages(self, paths):
        chosen = [self.checked(p) for p in paths]
        match = re.match(r"(.+?-M\d{2}_W_\d+)_", chosen[0].name, re.I)
        if not match:
            return dict(items=[], skipped=0)
        prefix = match[1] + "_"
        items, seen, skipped = [], set(), 0
        # BR2 may use the identical basename as its Doppler input.
        for directory in dict.fromkeys([p.parent for p in chosen] + self.roots):
            try:
                directory = self.checked(directory, True)
                candidates = sorted(p for p in directory.iterdir()
                                    if p.name.startswith(prefix) and p.suffix.lower() == ".fits")
            except (ValueError, OSError):
                skipped += 1
                continue
            for path in candidates:
                try:
                    path = self.checked(path)
                    st = path.stat()
                    if (st.st_dev, st.st_ino) in seen:
                        continue
                    header = fits.getheader(path, 0)
                    stage = next((v for k, v in STAGES if header.get(k)), None)
                    if not stage:
                        skipped += 1
                        continue
                    band = re.search(r"_bin(\d+)(?:_|\.)", path.name, re.I)
                    subband = str(header.get("SUBBAND", "")).lower().removeprefix("bin")
                    items.append(dict(path=str(path), stage=stage, band=subband or (band[1] if band else "")))
                    seen.add((st.st_dev, st.st_ino))
                except (ValueError, OSError, IndexError):
                    skipped += 1
        return dict(items=items, skipped=skipped)

    def checked(self, path, folder=False):
        p = Path(path)
        if not p.is_absolute():
            p = self.roots[0] / p
        resolved = p.resolve()
        if not any(resolved == r or r in resolved.parents for r in self.roots):
            raise ValueError("路径不在查看目录内")
        if folder:
            if not resolved.is_dir():
                raise ValueError("找不到目录")
            return resolved
        if resolved.suffix.lower() != ".fits" or not resolved.is_file():
            raise ValueError("请选择存在的 FITS 文件")
        return p

    def query(self, op, args):
        if op == "init":
            return dict(roots=list(map(str, self.roots)), initial=self.initial, workbench=True)
        if op == "list":
            directory = self.checked(args["dir"], True)
            children = sorted(directory.iterdir(), key=lambda p: p.name)
            folders, files = [], []
            for child in children:
                if child.name.startswith("."):
                    continue
                if child.suffix.lower() == ".fits":
                    files.append(child.name)
                elif child.is_dir():
                    folders.append(child.name)
            return dict(dir=str(directory), folders=folders, files=files,
                        parent=None if directory in self.roots else str(directory.parent))
        paths = args["paths"]
        if not 1 <= len(paths) <= 2:
            raise ValueError("请选择一个或两个文件")
        if op == "stages":
            return self.stages(paths)
        with ExitStack() as stack:
            products = [self.product(p, stack) for p in paths]
            if len(products) == 2 and products[0].path.samefile(products[1].path):
                raise ValueError("两个路径指向同一个文件，请另选一个")
            diff = bool(args.get("diff"))
            freq = align(products, diff)
            t = products[0].time
            nx, ny = len(freq), len(t)
            pol = int(args.get("pol", 0))
            if pol not in (0, 1):
                raise ValueError("偏振编号无效")
            series = [([p], pol) for p in products] if len(products) == 2 else [(products, i) for i in (0, 1)]
            if op == "pixel":
                x, y = int(args["x"]), int(args["y"])
                bounds((x, x+1, y, y+1), nx, ny)
                return dict(freq=float(freq[x]), mjd=float(t[y]), seconds=float((t[y]-t[0])*86400),
                            points=[ps[0].pixel(x, y, i) for ps, i in series])
            if diff:
                series.append((products, pol))
            box = bounds(args.get("box"), nx, ny)
            if op == "counts":
                if args.get("revision") != revision(products):
                    raise ValueError("数据已变化，请刷新视图")
                return dict(counts=[layer_counts(ps[0], i, box) for ps, i in series[:2]])
            mask = bool(args.get("mask", True))
            available = {k: v[0] for p in products for k, v in layers(p).items()}
            apply = tuple(sorted(set(args.get("exclude", []))))
            show = tuple(sorted(set(args.get("highlight", []))))
            if any(available.get(k) != "DPLREASON" for k in apply) or any(k not in available for k in show):
                raise ValueError("所选图层不可用，请重新选择。拟合保护仅供显示")
            if apply or show:
                mask = (mask, apply, show)
            transform = args.get("transform", "raw")
            ranges = args.get("ranges", [])
            if transform not in ("raw", "mean", "median") or not isinstance(ranges, list):
                raise ValueError("显示参数无效")
            if op == "export":
                return export_region(products, series, freq, t, box, mask, args)
            if op == "view" and "cached" in args:
                identity = ([p.file_key for p in products], pol, mask, diff,
                            bool(args.get("shared")), args.get("limits"), transform, ranges)
                source = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                tag = hashlib.sha256(json.dumps((source, box)).encode()).hexdigest()
                if args["cached"] == tag:
                    return dict(unchanged=True, tag=tag)
            panels = [self.summary(ps, i, box, mask, op == "view") for ps, i in series]
            if op == "view":
                for panel in panels:
                    mean = panel.pop("mean")
                    grid = panel["grid"]
                    shift = mean if transform == "mean" else (
                        float(np.nanmedian(grid)) if transform == "median" and panel["valid"] else 0.)
                    if transform != "raw":
                        panel["grid"] = grid - shift
                        panel["limits"] = [x - shift for x in panel["limits"]]
                        panel["shift"] = shift
                    if "ranges" in args:
                        panel["automatic"] = panel["limits"]
                shared = args.get("limits")
                if not shared and args.get("shared"):
                    shared = [min(p["limits"][0] for p in panels[:2]), max(p["limits"][1] for p in panels[:2])]
                for j, panel in enumerate(panels):
                    limits = ranges[j] if j < len(ranges) else None
                    colorize(panel, self.lut, limits or (shared if j < 2 else None))
            result = dict(panels=panels, box=box, nx=nx, ny=ny, f0=float(freq[0]), f1=float(freq[-1]),
                          products=[p.info() for p in products])
            if op == "view" and "cached" in args:
                result.update(tag=tag, source=source)
            if "ranges" in args:
                result["layers"] = available
                result["revision"] = revision(products)
                axes = hashlib.sha256(freq.tobytes())
                axes.update(t.tobytes())
                axes.update(json.dumps((nx, ny, products[0].frame, products[0].identity)).encode())
                result["axes"] = axes.hexdigest()
            return result


class ViewerPage(tornado.web.RequestHandler):
    def get(self):
        self.set_header("Cache-Control", "no-store")
        if self.settings.get("mask_state") is not None and self.get_query_argument("advanced","")!="1":
            self.redirect("/",permanent=False)
            return
        self.write(Path(__file__).with_name("tod_inspector.html").read_text(encoding="utf-8"))


class ViewerAPI(tornado.web.RequestHandler):
    async def post(self, op):
        if self.request.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise tornado.web.HTTPError(415)
        self.set_header("Cache-Control", "no-store")
        viewer = self.settings["inspector"]
        try:
            args = json.loads(self.request.body)
            result = await asyncio.get_running_loop().run_in_executor(viewer.worker, viewer.query, op, args)
            if op == "init":
                editor = self.settings.get("mask_state")
                result["editing"] = editor is not None
                if editor:
                    result["idrifts"] = editor.idrifts
            self.write(result)
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            self.set_status(400)
            self.write(dict(error=str(exc)))


def routes():
    return [(r"/tod/?", ViewerPage), (r"/tod/api/(init|list|stages|view|spectrum|pixel|counts|export)", ViewerAPI)]
