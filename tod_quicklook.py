"""Read-only quicklook pages. Only the editor's configured T groups can be opened."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


def inside(root, path):
    path = (root / path).resolve(strict=True)
    path.relative_to(root)
    return path


def record(root, serial):
    base = Path("records") / serial
    inside(root, base / "display.npz")
    return json.loads(inside(root, base / "record.json").read_text(encoding="utf8"))


def encode(grid, bounds, palette):
    """One byte per displayed bin, plus a distinct no-data index."""
    lo, hi = bounds
    scaled = np.where(np.isfinite(grid), np.clip((grid - lo) / (hi - lo) * 64, 0, 63), 64)
    image = Image.fromarray(scaled.astype(np.uint8))
    image.putpalette(palette)
    stream = io.BytesIO()
    image.save(stream, "PNG", compress_level=1)
    return base64.b64encode(stream.getvalue()).decode("ascii")


class Quicklook:
    def __init__(self, root):
        self.pages = []
        self.dirs = []
        if root is None:
            return
        root = root.resolve(strict=True)
        if (root / "records").is_dir():
            files = sorted(p.name for p in inside(root, "records").iterdir()
                           if re.fullmatch(r"[0-9]{4}", p.name))
            rows = [dict(output=".", files=files)]
            stamp = ""
        else:
            manifest = json.loads(inside(root, "manifest.json").read_text(encoding="utf8"))
            rows, stamp = manifest["rows"], manifest.get("time", "")[:10]
        for row in rows:
            directory = inside(root, row["output"])
            files = row["files"]
            if not files or files != sorted(set(files)) or not all(re.fullmatch(r"[0-9]{4}", n) for n in files):
                raise ValueError("速览文件列表缺失、重复或顺序错误")
            first = record(directory, files[0])["stats"]
            scan, window = first["scan"], first["window"]
            stripe = row.get("stripe", scan)
            if stripe.split("__")[0] != scan:
                raise ValueError("速览清单与观测名不一致")
            key = hashlib.sha256(str(directory).encode()).hexdigest()[:24]
            for start in range(0, len(files), 49):
                self.dirs.append(directory)
                self.pages.append(dict(id=row.get("id"), scan=scan, window=window, stripe=stripe,
                                       files=files[start:start+49], stamp=stamp, key=key))

    def page(self, index):
        if not 0 <= index < len(self.pages):
            raise ValueError("速览页码超出范围")
        return self.pages[index], self.dirs[index]

    def render(self, index):
        # Import the shared diagnostic code only when a snapshot is requested.
        import matplotlib as mpl
        from quicklook import BLOCK, contrast_page, read_page, wf

        page, directory = self.page(index)
        for serial in page["files"]:
            stats = record(directory, serial)["stats"]
            if (stats["scan"], stats["window"]) != (page["scan"], page["window"]):
                raise ValueError("速览观测或窗口不匹配")
        freq, panels = read_page(directory, page["files"])
        if not np.all(np.diff(freq) > 0):
            raise ValueError("速览需要递增的频率轴")
        panels, bounds = contrast_page(panels)
        colors = mpl.colormaps["viridis"].resampled(64)(range(64), bytes=True)[:, :3]
        palette = colors.tobytes() + bytes((217, 223, 227))
        files = []
        for stat, values in panels:
            files.append(dict(serial=stat["nfile"], nt=stat["shape"][0],
                              pct=[round(100*m/stat["samples_per_pol"], 2) for m in stat["masked"]],
                              images=[encode(values[..., j], bounds, palette) for j in range(2)]))
        return dict(files=files, bounds=bounds, edges=wf.block_edges(freq, BLOCK[1]).tolist(),
                    block=BLOCK, colors=colors.tolist(), nt=max(f["nt"] for f in files))

    def target(self, state, index, serial, row, col):
        page, directory = self.page(index)
        if serial not in page["files"]:
            raise ValueError("文件不在当前速览页")
        doc = record(directory, serial)
        stats = doc["stats"]
        if (stats["scan"], stats["window"], stats["nfile"]) != (page["scan"], page["window"], serial):
            raise ValueError("速览来源已改变")
        matches = [g for stripe in state.stripes for g in stripe.groups
                   if (g.scan_name, g.window, g.serial) == (page["scan"], page["window"], serial)]
        if len(matches) != 1:
            raise ValueError("此条带未配置唯一的 T 标注目录，仍可浏览和收藏")
        group = matches[0]
        sources = {s["beam"]: s for s in doc["sources"][1:]}
        t0, f0 = row * doc["block"][0], col * doc["block"][1]
        if not (0 <= t0 < stats["shape"][0] and 0 <= f0 < stats["shape"][1]):
            raise ValueError("定位超出原始记录或频率范围")
        # Never use a path supplied by the browser or snapshot to grant access.
        choices = []
        for item in group.files:
            source = sources[item.beam]
            path = state.viewer.checked(item.path.absolute())
            meta = path.stat()
            ref = source["T"]
            if (str(path.resolve()), meta.st_size, meta.st_mtime_ns) != (
                    ref["path"], ref["bytes"], ref["mtime_ns"]):
                raise ValueError("当前 T 文件与速览来源不同，已停止跳转")
            if source["records"] >= min(t0 + doc["block"][0], stats["shape"][0]):
                choices.append(item)
        if not choices:
            raise ValueError("当前束没有覆盖该记录")
        item = next((i for i in choices if i.beam == state.selected_beam), choices[0])
        return state.resolve_tod(state.viewer, item.path.absolute())
