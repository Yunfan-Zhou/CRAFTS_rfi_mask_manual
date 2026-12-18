"""Build a self-contained four-column browser for one reviewed stripe."""
from __future__ import annotations

import argparse
import base64
import json
import tempfile
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np

from figure_export import save_diagnostic_png
from quicklook import BLOCK, wf
from tod_quicklook import COLUMNS, MODES, ROWS, Quicklook, profile_png

INK, MUTED, ACCENT = "#152d41", "#455e71", "#006d70"
NAMES = {"t": "T", "swr": "T + SWR", "bpr": "T + SWR + BPR"}
SCOPES = {
    "raw": "No additional time median removed",
    "file": "Time median removed per frequency bin within each file",
    "column": "Time median removed per frequency bin within each column",
    "stripe": "Time median removed per frequency bin across all {total} files",
}


def draw(freq, panels, pol, title, bounds, mode, total):
    """Use one mesh per column. A short final file ends at its real last record."""
    fig = Figure(figsize=(20, 16), facecolor="white")

    def label(x, y, text, size, color=INK, bold=False, ha="left"):
        fig.text(x, y, text, fontsize=size, va="center", color=color,
                 weight="bold" if bold else "normal", ha=ha)

    left, bottom, top = .046, .066, .853
    height = (top - bottom) / ROWS
    stride = (.989 - left + .034) / COLUMNS
    width = stride - .034
    label(.026, .963, ("XX", "YY")[pol] + "   /   " + title, 18, bold=True)
    label(.026, .929, "19-beam mean   /   " + SCOPES[mode].format(total=total), 12, ACCENT, True)
    label(.026, .902, "Time ↓ within each column, then →    •    Masked samples (%) = "
          "OneChannel ∪ SAT1380 ∪ manual T    •    Grey = no valid data", 10, MUTED)
    label(.979, .967, "CRAFTS   /   RFI only   /   Stage review 1.0.0", 10, MUTED, ha="right")
    label(.663, .939, "Temperature  (K)" if mode == "raw" else "Temperature change  (K)", 10, bold=True)
    label(.979, .939, wf.mean_label(*BLOCK), 10, MUTED, ha="right")
    x = wf.block_edges(freq, BLOCK[1])
    maximum = max(stat["shape"][0] for stat, _ in panels)
    palette = mpl.colormaps["viridis"].resampled(64).with_extremes(bad="#d9dfe3")
    layout = []
    for col, start in enumerate(range(0, len(panels), ROWS)):
        group = panels[start:start + ROWS]
        x0 = left + stride * col
        window = group[0][0]["window"]
        first, last = group[0][0]["nfile"], group[-1][0]["nfile"]
        label(x0 - .003, top + .015, "Record", 8.2, MUTED, True, "right")
        label(x0 + width / 2, top + .015, window + first +
              (" – " + window + last if first != last else ""), 10, ACCENT, True, "center")
        edges, ticks, data = [], [], []
        for row, (stat, values) in enumerate(group):
            y1 = top - row * height
            nt = stat["shape"][0]
            yy = wf.block_edges(np.arange(nt), BLOCK[0]) + row * maximum
            if edges and yy[0] != edges[-1]:
                # Preserve the gap after a short file without stretching its data.
                edges.append(yy[0])
                data.append(np.full((1, len(x) - 1), np.nan))
            edges.extend(yy[1:] if row else yy)
            data.append(values[..., pol])
            ticks.extend(row * maximum + t for t in range(0, nt, 512))
            pct = 100 * stat["masked"][pol] / stat["samples_per_pol"]
            number = str(int(stat["nfile"]))
            label(x0 - .003, y1 - .080 * height, number, 10, INK, True, "right")
            label(x0 - .003, y1 - .173 * height, f"{pct:.2f}%", 8.1, ACCENT, ha="right")
            layout.append(dict(n=number, rect=[x0, y1 - height, width, height], records=nt))
        ax = fig.add_axes([x0, top - height * len(group), width, height * len(group)])
        mesh = ax.pcolormesh(x, edges, np.concatenate(data), shading="flat", antialiased=False,
                             cmap=palette, vmin=bounds[0], vmax=bounds[1])
        ax.set_facecolor("#f4f6f7")
        ax.set_ylim(maximum * len(group) - .5, -.5)
        if x[0] < 1330 and x[-1] > 1410:
            ax.set_xticks([1330, 1350, 1370, 1390, 1410])
        ax.set_xlim(x[0], x[-1])
        ax.set_yticks(ticks, labels=[str(t % maximum) for t in ticks])
        ax.tick_params(length=2.2, colors=MUTED, labelsize=7.8, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(mesh, cax=fig.add_axes([.663, .916, .316, .012]),
                      orientation="horizontal", extend="both")
    cb.ax.tick_params(labelsize=9, length=2, colors=MUTED)
    cb.outline.set_visible(False)
    label(.5, .017, "Observed frequency  (MHz)", 11, MUTED, ha="center")
    return fig, dict(edges=x.tolist(), nt=maximum, layout=layout)


def export(snapshot, target, label, focus):
    if not (snapshot / "records").is_dir():
        raise ValueError("Expected one snapshot containing records/")
    catalog = Quicklook(snapshot)
    first = catalog.pages[0]
    template = Path(__file__).with_name("quicklook_review.html").read_text(encoding="utf8")
    start, end = template.split("<!-- SNAPSHOT -->")
    meta = dict(stages=first["stages"], total=first["total"], label=label or first["scan"],
                pages=[], focus=focus, profiles=first["profiles"])
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        draft = Path(temp) / "review.html"
        png = Path(temp) / "view.png"
        with draft.open("w", encoding="utf8") as out:
            out.write(start + "<script>const embedded={\n")
            if first["profiles"]:
                out.write('"profiles.png":"data:image/png;base64,' + profile_png(snapshot.resolve()) + '",\n')
            for index, page in enumerate(catalog.pages):
                scales = {}
                for stage in first["stages"]:
                    title = "    /    ".join(filter(None, (NAMES[stage], label, page["stripe"], page["stamp"])))
                    for mode in MODES:
                        freq, panels, bounds = catalog.arrays(index, stage, mode)
                        scales[stage + "-" + mode] = bounds
                        for pol in range(2):
                            key = f"{index}-{stage}-{mode}{pol}.png"
                            fig, axes = draw(freq, panels, pol, title, bounds, mode, page["total"])
                            save_diagnostic_png(fig, png, dpi=110)
                            fig.clear()
                            encoded = base64.b64encode(png.read_bytes()).decode("ascii")
                            out.write(f'"{key}":"data:image/png;base64,{encoded}",\n')
                meta["pages"].append(dict(**axes, scales=scales))
            for serial, record, mhz in focus:
                item = next((entry for page in meta["pages"] for entry in page["layout"]
                             if entry["n"] == str(int(serial))), None)
                if (not item or not 0 <= int(record) < item["records"]
                        or not axes["edges"][0] <= float(mhz) < axes["edges"][-1]):
                    raise ValueError(f"Focus outside snapshot: {serial}, {record}, {mhz}")
            # Avoid embedding user-supplied HTML in an executable script.
            out.write("};const snapshot=" + json.dumps(meta).replace("<", r"\u003c") + ";</script>" + end)
        draft.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("html", type=Path)
    parser.add_argument("--label", default="")
    parser.add_argument("--focus", nargs=3, action="append", default=[], metavar=("NFILE", "RECORD", "MHZ"))
    args = parser.parse_args()
    export(args.snapshot, args.html, args.label, args.focus)
