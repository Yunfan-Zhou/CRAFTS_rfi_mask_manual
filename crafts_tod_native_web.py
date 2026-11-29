#!/usr/bin/env python3
"""Responsive browser UI for manual CRAFTS TOD masking.

The browser draws selections, axes, and spectra locally.  The server only loads
the exact-grid arrays, emits bounded PNG views, and writes the existing
manual-only JSON/NPZ products.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from io import BytesIO
import json
import hashlib
from pathlib import Path
import threading
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image
import tornado.ioloop
import tornado.web

from crafts_tod_mask import (
    _read_axes,
    AutoMaskDirectories,
    BeamAveragedTod,
    MaskDocument,
    PolarizationMask,
    SharedRegion,
    REGION_FIELDS,
    EXPECTED_BEAMS,
    additional_beam_layers,
    SingleBeamTod,
    beam_mask_path,
    build_mask,
    discover_groups,
    load_beam_averaged_tod_with_auto_masks,
    load_single_beam_tod_with_auto_masks,
    load_mask_document,
    mask_document_region_summary,
    mask_path,
    masked_time_average,
    normalize_document,
    save_beam_mask_products,
    save_mask_document,
    validate_quality_label,
)


APP_VERSION = "manual-rfi-web-1.6.0"
DEFAULT_INPUT_DIR = Path(
    "/data71/common_storage/zhouyunfan/test_codex20260722/oldpipeline/test_all/"
    "gzn_20260831/five_stripes_current_modules_0001_0010_v2/server_data/"
    "ZD2022_1_2/Dec+2654_22_09__20230716"
)
DEFAULT_MASK_DIR = Path(
    "/data71/common_storage/zhouyunfan/test_codex20260722/oldpipeline/test_all/"
    "crafts_rfi_manual_masks/Dec+2654_22_09__20230716"
)


def _jsonable_document(document: MaskDocument) -> dict[str, Any]:
    return asdict(document)


def visible_regions(doc, pol, beam):
    layers = [("common", doc.polarizations[pol])]
    if beam:
        layers.append(("private", doc.beam_polarizations[beam][pol]))
    for scope, layer in layers:
        for kind in REGION_FIELDS:
            for index, geometry in enumerate(getattr(layer, kind)):
                yield dict(scope=scope, kind=kind, pol=pol, index=index, geometry=geometry)
    for index, region in enumerate(doc.shared_regions):
        if region.pol == pol and beam not in region.excluded_beams:
            yield dict(scope="shared", kind=region.kind, pol=pol, index=index, geometry=region.geometry)


def region_overlaps(kind, geometry, f0, f1, start, stop):
    if kind != "time_ranges_records":
        lo, hi = geometry["frequency_mhz"] if kind == "boxes" else geometry
        if hi < f0 or lo > f1:
            return False
    if kind != "frequency_ranges_mhz":
        lo, hi = geometry["records"] if kind == "boxes" else geometry
        if hi <= start or lo >= stop:
            return False
    return True


def translate_region(kind, geometry, direction, freq, ntime):
    updated = copy.deepcopy(geometry)
    horizontal = direction in ("left", "right")
    if horizontal and kind != "time_ranges_records" and len(freq) > 1:
        interval = updated["frequency_mhz"] if kind == "boxes" else updated
        step = float(np.median(np.diff(freq))) * (1 if direction == "right" else -1)
        delta = max(freq[0] - interval[0], min(freq[-1] - interval[1], step))
    elif not horizontal and kind != "frequency_ranges_mhz":
        interval = updated["records"] if kind == "boxes" else updated
        delta = max(-interval[0], min(ntime - interval[1], 1 if direction == "up" else -1))
    else:
        return updated
    interval[:] = [value + delta for value in interval]
    return updated


def change_region(doc, ref, beam, replacement):
    """Return the destination scope, preserving other beams' common geometry."""
    scope, kind, pol, index = (ref[k] for k in ("scope", "kind", "pol", "index"))
    if scope == "shared":
        region = doc.shared_regions[index]
        if beam:
            region.excluded_beams.append(beam)
            if set(region.excluded_beams) == set(EXPECTED_BEAMS):
                doc.shared_regions.pop(index)
        elif replacement is None:
            doc.shared_regions.pop(index)
        else:
            region.geometry = replacement
            return scope
    else:
        source = doc.polarizations if scope == "common" else doc.beam_polarizations[beam]
        geometry = getattr(source[pol], kind).pop(index)
        if beam and scope == "common":
            doc.shared_regions.append(SharedRegion(pol, kind, geometry, [beam]))
    if replacement is not None:
        target = doc.beam_polarizations[beam] if beam else doc.polarizations
        getattr(target[pol], kind).append(replacement)
    return "private" if beam else "common"


def _viridis_lut() -> np.ndarray:
    # Compact samples from viridis, interpolated to 256 entries.  Keeping the
    # LUT here avoids importing Matplotlib and its rendering stack.
    anchors = np.asarray(
        [
            (68, 1, 84), (71, 44, 122), (59, 82, 139), (44, 113, 142),
            (33, 145, 140), (39, 173, 129), (92, 200, 99),
            (170, 220, 50), (253, 231, 37),
        ],
        dtype=np.float32,
    )
    x = np.linspace(0.0, 1.0, len(anchors))
    xi = np.linspace(0.0, 1.0, 256)
    return np.stack([np.interp(xi, x, anchors[:, channel]) for channel in range(3)], axis=1).astype(np.uint8)


VIRIDIS = _viridis_lut()
INVALID_RGB = np.asarray((108, 116, 126), dtype=np.uint8)


def _bounded_indices(length: int, low: int, high: int, maximum: int) -> np.ndarray:
    low = max(0, min(int(low), length - 1))
    high = max(low + 1, min(int(high), length))
    count = min(maximum, high - low)
    if count >= high - low:
        return np.arange(low, high, dtype=np.int64)
    # Center sampling is intentionally used for speed.  Zooming reveals the
    # exact channels/records, while automatic masks are separately max-pooled.
    return np.linspace(low, high - 1, count, dtype=np.int64)


def _mask_pool(
    mask: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    height: int,
    width: int,
    thickness: int = 1,
) -> np.ndarray:
    """Max-pool a mask/count layer so narrow RFI remains visible."""
    source = np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=np.uint8)
    source_height, source_width = source.shape
    factor_y = max(1, int(np.ceil(source_height / height)))
    factor_x = max(1, int(np.ceil(source_width / width)))
    pooled_height = int(np.ceil(source_height / factor_y))
    pooled_width = int(np.ceil(source_width / factor_x))
    padded = np.zeros((pooled_height * factor_y, pooled_width * factor_x), dtype=np.uint8)
    padded[:source_height, :source_width] = source
    pooled = padded.reshape(pooled_height, factor_y, pooled_width, factor_x)
    # Reduce records first to scan contiguous frequency rows before channel bins.
    pooled = pooled.max(axis=1).max(axis=2)
    if pooled.shape != (height, width):
        pooled = np.asarray(
            Image.fromarray(pooled).resize((width, height), resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    # Display-only dilation along frequency.  Thin one-channel RFI remains easy
    # to see through the SSH preview without changing the underlying mask data.
    thickness = max(0, min(int(thickness), 4))
    thickened = pooled.copy()
    for offset in range(1, thickness + 1):
        thickened[:, offset:] = np.maximum(thickened[:, offset:], pooled[:, :-offset])
        thickened[:, :-offset] = np.maximum(thickened[:, :-offset], pooled[:, offset:])
    return thickened


def render_view_image(
    values: np.ndarray,
    auto_counts: np.ndarray | None,
    *,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    width: int,
    height: int,
    contrast: int,
    auto_width: int = 1,
    value_mask: np.ndarray | None = None,
    auto_total_beams: int = 19,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[bytes, float, float, float, float]:
    width = max(1, min(int(width), 3200))
    height = max(1, min(int(height), 1600))
    yi = _bounded_indices(values.shape[0], y0, y1, height)
    xi = _bounded_indices(values.shape[1], x0, x1, width)
    sampled = values[np.ix_(yi, xi)]
    if value_mask is not None:
        if value_mask.shape != values.shape:
            raise ValueError("value_mask must match values")
        sampled = sampled.copy()
        sampled[value_mask[np.ix_(yi, xi)]] = np.nan
    finite = sampled[np.isfinite(sampled)]
    percentiles = ((0.5, 99.5), (1.0, 99.0), (2.0, 98.0), (5.0, 95.0))
    if finite.size:
        auto_lo, auto_hi = np.percentile(
            finite, percentiles[int(contrast) % len(percentiles)]
        )
    else:
        auto_lo, auto_hi = -1.0, 1.0
    if not np.isfinite(auto_lo) or not np.isfinite(auto_hi) or auto_lo == auto_hi:
        auto_lo, auto_hi = -1.0, 1.0
    custom_limits_valid = (
        vmin is not None
        and vmax is not None
        and np.isfinite(vmin)
        and np.isfinite(vmax)
        and vmax > vmin
    )
    lo, hi = (float(vmin), float(vmax)) if custom_limits_valid else (auto_lo, auto_hi)
    invalid = ~np.isfinite(sampled)
    scaled = np.nan_to_num((sampled - lo) / (hi - lo), nan=0.0, posinf=1.0, neginf=0.0)
    rgb = VIRIDIS[np.clip(np.rint(scaled * 255.0), 0, 255).astype(np.uint8)]
    if auto_counts is not None:
        pooled = _mask_pool(
            auto_counts,
            y0,
            y1,
            x0,
            x1,
            len(yi),
            len(xi),
            thickness=auto_width,
        )
        denominator = max(1, int(auto_total_beams))
        alpha = np.minimum(0.62, 0.25 + pooled.astype(np.float32) / denominator * 0.37)
        active = pooled > 0
        orange = np.asarray((255, 126, 20), dtype=np.float32)
        rgb[active] = (
            rgb[active].astype(np.float32) * (1.0 - alpha[active, None])
            + orange * alpha[active, None]
        ).astype(np.uint8)
    # A fully invalid 19-beam pixel is NaN, not a very low measurement.  Paint
    # it neutral grey after all overlays so it cannot be mistaken for either
    # the bottom of viridis or an automatic-RFI highlight.
    rgb[invalid] = INVALID_RGB
    image = Image.fromarray(np.flipud(rgb))
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=80, subsampling=1, optimize=False)
    return (
        stream.getvalue(),
        float(lo),
        float(hi),
        float(auto_lo),
        float(auto_hi),
    )


def group_idrifts(groups, catalog):
    if catalog is None:
        return {}
    with Path(catalog).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(row["source_name"], row["obsdate"]): int(row["idrift"]) for row in rows}
    result = {}
    for group in groups:
        parts = group.files[0].path.parts
        for (scan, date), number in lookup.items():
            if scan == group.scan_name and (date in parts or f"{scan}__{date}" in parts):
                result[group.key] = number
    return result


class NativeMaskState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.default_dir = Path(args.mask_dir).resolve()
        self.save_root = Path(getattr(args, "save_root", None) or self.default_dir.parent).resolve()
        self.default_dir.relative_to(self.save_root)
        args.mask_dir = self.default_dir
        self.disk_signature = None
        self.saved_annotations_loaded = False
        self.last_saved = ""
        self.apply_manual_mean = False
        self.manual_mean_epoch = 0
        self.manual_display = None
        self.manual_beam_cache = None
        self.profiles = {}
        self.args = args
        self.groups = discover_groups(args.input_dir)
        if not self.groups:
            raise FileNotFoundError(f"No *_T.fits groups found under {args.input_dir}")
        self.idrifts = group_idrifts(self.groups, getattr(args, "idrift_catalog", None))
        self.index = self._target_index(args.target)
        self.aggregate: BeamAveragedTod | None = None
        self.document = MaskDocument.empty(self.groups[self.index])
        self.frequency = np.empty(0, dtype=np.float64)
        self.mjd = np.empty(0, dtype=np.float64)
        self.local_medians = [0.0, 0.0]
        self.spectra = {
            False: np.empty((0, 2), dtype=np.float64),
            True: np.empty((0, 2), dtype=np.float64),
        }
        self.view_mode = "mean"
        self.selected_beam = "M01"
        self.single: SingleBeamTod | None = None
        self.single_medians = [0.0, 0.0]
        self.single_spectra = {
            False: np.empty((0, 2), dtype=np.float64),
            True: np.empty((0, 2), dtype=np.float64),
        }
        self.single_loading = False
        self.spectrum_revision = 0
        self.spectrum_content_revision = 0
        self._spectrum_request_token = 0
        self._spectrum_task: asyncio.Task[None] | None = None
        self._view_request_token = 0
        self.revision = 0
        self.dirty = False
        self.phase = "starting"
        self.busy = True
        self.message = "Starting native web UI"
        self.logs: list[dict[str, Any]] = []
        self.undo_stack: list[MaskDocument] = []
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="crafts-data")
        self.render_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="crafts-view")
        self.image_cache: dict[
            tuple[Any, ...], tuple[bytes, float, float, float, float]
        ] = {}
        self.load_token = 0
        self._log(self.message, "starting", True)

    @property
    def group(self):
        return self.groups[self.index]

    def _target_index(self, target: str | None) -> int:
        if not target:
            return 0
        target = target.strip()
        for index, group in enumerate(self.groups):
            if target in {group.key, group.serial, f"{group.scan_name}:{group.serial}"}:
                return index
        raise ValueError(f"Target {target!r} not found")

    def _log(self, message: str, phase: str | None = None, busy: bool | None = None) -> None:
        with self.lock:
            if phase is not None:
                self.phase = phase
            if busy is not None:
                self.busy = busy
            self.message = message
            self.logs.append({"time": time.strftime("%H:%M:%S"), "message": message})
            self.logs = self.logs[-120:]
        print(message, flush=True)

    def public_state(self) -> dict[str, Any]:
        with self.lock:
            ready = self.aggregate is not None and self.phase not in {"loading", "beam-loading", "error"}
            pending = self.apply_manual_mean and self.manual_display is None
            group = self.group
            return {
                "idrift": self.idrifts.get(group.key),
                "version": APP_VERSION, "save_dir": str(self.args.mask_dir),
                "save_root": str(self.save_root), "default_dir": str(self.default_dir),
                "save_file": str(mask_path(self.args.mask_dir, group)), "last_saved": self.last_saved,
                "warnings": list(self.aggregate.warnings) if self.aggregate else [],
                "phase": self.phase,
                "busy": self.busy,
                "message": self.message,
                "ready": ready and not pending,
                "apply_manual_mean": self.apply_manual_mean,
                "manual_mean_pending": pending,
                "manual_mean_epoch": self.manual_mean_epoch,
                "dirty": self.dirty,
                "saved_annotations_loaded": self.saved_annotations_loaded,
                "revision": self.revision,
                "spectrum_revision": self.spectrum_revision,
                "index": self.index,
                "group_count": len(self.groups),
                "group": {"scan": group.scan_name, "serial": group.serial, "key": group.key, "beams": list(group.beams)},
                "groups": [{"index": i, "scan": g.scan_name, "serial": g.serial, "done": mask_path(self.args.mask_dir, g).exists()} for i, g in enumerate(self.groups)],
                "shape": [len(self.mjd), len(self.frequency)],
                "frequency_range": [float(self.frequency[0]), float(self.frequency[-1])] if len(self.frequency) else None,
                "frequency_step_mhz": float(np.nanmedian(np.diff(self.frequency))) if len(self.frequency) > 1 else None,
                "mjd_range": [float(self.mjd[0]), float(self.mjd[-1])] if len(self.mjd) else None,
                "local_medians": self.local_medians,
                "auto_available": dict(self.aggregate.layer_available_beams) if self.aggregate else {},
                "view_mode": self.view_mode,
                "selected_beam": self.selected_beam,
                "single_loaded_beam": self.single.beam if self.single is not None else None,
                "single_loading": self.single_loading,
                "document": _jsonable_document(self.document),
                "logs": list(self.logs),
            }

    async def load(self, index: int | None = None) -> None:
        with self.lock:
            if self.dirty and index is not None and index != self.index:
                raise ValueError("Unsaved edits: save or revert before changing nfile")
            if index is not None:
                self.index = index % len(self.groups)
            self.apply_manual_mean = False
            self.manual_display = None
            self.manual_beam_cache = None
            self.saved_annotations_loaded = False
            self.load_token += 1
            token = self.load_token
            self.aggregate = None
            self.frequency = np.empty(0)
            self.mjd = np.empty(0)
            self.spectra = {
                False: np.empty((0, 2), dtype=np.float64),
                True: np.empty((0, 2), dtype=np.float64),
            }
            self.view_mode = "mean"
            self.single = None
            self.single_medians = [0.0, 0.0]
            self.single_spectra = {
                False: np.empty((0, 2), dtype=np.float64),
                True: np.empty((0, 2), dtype=np.float64),
            }
            self.single_loading = False
            self.image_cache.clear()
            self._log(f"Loading {self.group.scan_name}:{self.group.serial} (19 beams)", "loading", True)
        loop = asyncio.get_running_loop()
        try:
            aggregate = await loop.run_in_executor(
                self.executor,
                lambda: load_beam_averaged_tod_with_auto_masks(
                    self.group,
                    AutoMaskDirectories(self.args.one_channel_dir, self.args.sat1380_dir),
                    block_records=self.args.block_records,
                    progress=lambda message: self._log(message, "loading", True),
                    require_all_masks=self.args.require_all_auto_masks,
                    allow_short_tail=True,
                ),
            )
            native_record_counts = {item.beam: len(_read_axes(item.path)[1]) for item in self.group.files}
            with self.lock:
                if token != self.load_token:
                    return
                self.native_record_counts = native_record_counts
                self.aggregate = aggregate
                self.frequency = aggregate.frequency_mhz
                self.mjd = aggregate.mjd
                self.document = self.read_saved(self.args.mask_dir)
                self.document.auto_mask_files = aggregate.auto_mask_files
                self.local_medians = []
                for pol in (0, 1):
                    sample = aggregate.raw_mean[::max(1, aggregate.raw_mean.shape[0] // 400), ::max(1, aggregate.raw_mean.shape[1] // 1200), pol]
                    median = float(np.nanmedian(sample))
                    self.local_medians.append(median)
                    aggregate.raw_mean[:, :, pol] -= median
                    aggregate.auto_masked_mean[:, :, pol] -= median
                for warning in aggregate.warnings:
                    self._log(warning)
                self.undo_stack.clear()
                self.dirty = False
                self.revision += 1
                self._log(f"Ready: {self.group.scan_name}:{self.group.serial}; drag to create a manual mask", "ready", False)
            self.schedule_spectrum()
        except Exception as error:
            self._log(f"ERROR: {error}", "error", False)
            traceback.print_exc()

    async def set_view(self, view_mode: str, beam: str | None = None) -> None:
        view_mode = str(view_mode).lower()
        if view_mode not in {"mean", "single"}:
            raise ValueError(f"Unknown view mode: {view_mode!r}")
        with self.lock:
            if self.aggregate is None:
                raise ValueError("Data are still loading")
            if view_mode == "mean":
                self._view_request_token += 1
                self.view_mode = "mean"
                self.single_loading = False
                self.image_cache.clear()
                self._log("Showing 19-beam mean", "ready", False)
                return
            beam = str(beam or self.selected_beam).upper()
            item = next((candidate for candidate in self.group.files if candidate.beam == beam), None)
            if item is None:
                raise ValueError(f"Beam {beam!r} is not available")
            if self.apply_manual_mean:
                self.set_manual_mean(self.group.key, False)
            self._view_request_token += 1
            request_token = self._view_request_token
            load_token = self.load_token
            aggregate = self.aggregate
            self.selected_beam = beam
            if self.single is not None and self.single.beam == beam:
                self.view_mode = "single"
                self.single_loading = False
                self.image_cache.clear()
                self._log(f"Showing single beam {beam}", "ready", False)
                return
            group_key = self.group.key
            reference_frequency = self.frequency.copy()
            reference_mjd = self.mjd.copy()
            self.view_mode = "single"
            self.single_loading = True
            self._log(f"Loading single beam {beam}", "beam-loading", True)

        def read_single() -> tuple[SingleBeamTod, list[float]]:
            single = load_single_beam_tod_with_auto_masks(
                item,
                AutoMaskDirectories(self.args.one_channel_dir, self.args.sat1380_dir),
                block_records=self.args.block_records,
                require_all_masks=self.args.require_all_auto_masks,
                reference_mjd=reference_mjd,
            )
            if not np.allclose(single.frequency_mhz, reference_frequency, rtol=0.0, atol=1.0e-7):
                raise ValueError(f"Frequency axis mismatch for {beam}")
            if not np.allclose(single.mjd, reference_mjd, rtol=0.0, atol=1.0e-10):
                raise ValueError(f"MJD axis mismatch for {beam}")
            medians = []
            for pol in (0, 1):
                sample = single.raw[
                    ::max(1, single.raw.shape[0] // 400),
                    ::max(1, single.raw.shape[1] // 1200),
                    pol,
                ]
                median = float(np.nanmedian(sample))
                medians.append(median)
                single.raw[:, :, pol] -= median
            return single, medians

        try:
            single, medians = await asyncio.get_running_loop().run_in_executor(
                self.executor, read_single
            )
            with self.lock:
                if (
                    request_token != self._view_request_token
                    or load_token != self.load_token
                    or aggregate is not self.aggregate
                    or self.group.key != group_key
                ):
                    return
                self.single = single
                self.single_medians = medians
                self.single_spectra = {
                    False: np.empty((0, 2), dtype=np.float64),
                    True: np.empty((0, 2), dtype=np.float64),
                }
                self.view_mode = "single"
                self.single_loading = False
                self.image_cache.clear()
                self._log(f"Showing single beam {beam}", "ready", False)
            self.schedule_spectrum()
        except Exception as error:
            with self.lock:
                if (
                    request_token != self._view_request_token
                    or load_token != self.load_token
                    or aggregate is not self.aggregate
                ):
                    return
                self.single_loading = False
                self.view_mode = "mean"
                self._log(f"SINGLE BEAM ERROR: {error}", "ready", False)
            raise

    def _push_undo(self) -> None:
        self.undo_stack.append(copy.deepcopy(self.document))
        self.undo_stack = self.undo_stack[-50:]

    def edit(self, payload: dict[str, Any]) -> None:
        with self.lock:
            if self.aggregate is None:
                raise ValueError("Data are still loading")
            mode = str(payload["mode"])
            pol = int(payload["pol"])
            targets = (0, 1) if bool(payload.get("both")) else (pol,)
            x0, x1 = sorted((float(payload["f0"]), float(payload["f1"])))
            start, stop = sorted((int(np.floor(payload["t0"])), int(np.ceil(payload["t1"]))))
            x0 = max(float(self.frequency[0]), x0)
            x1 = min(float(self.frequency[-1]), x1)
            start = max(0, start)
            stop = min(len(self.mjd), stop)
            if x1 <= x0 or stop <= start:
                raise ValueError("Empty selection")
            self._push_undo()
            if self.view_mode == "single":
                layers = self.document.beam_polarizations.setdefault(
                    self.selected_beam,
                    [PolarizationMask(), PolarizationMask()],
                )
                scope_label = self.selected_beam
            else:
                layers = self.document.polarizations
                scope_label = "Mean"
            for target in targets:
                item = layers[target]
                if mode == "frequency":
                    item.frequency_ranges_mhz.append([x0, x1])
                elif mode == "time":
                    item.time_ranges_records.append([start, stop])
                elif mode == "box":
                    item.boxes.append({"frequency_mhz": [x0, x1], "records": [start, stop]})
                elif mode == "delete":
                    for kind in REGION_FIELDS:
                        entries = getattr(item, kind)
                        entries[:] = [g for g in entries if not region_overlaps(kind, g, x0, x1, start, stop)]
                    if self.view_mode == "mean":
                        self.document.shared_regions[:] = [
                            r for r in self.document.shared_regions if r.pol != target
                            or not region_overlaps(r.kind, r.geometry, x0, x1, start, stop)
                        ]
                else:
                    raise ValueError(f"Unknown edit mode: {mode}")
            normalize_document(self.document)
            self.document.done = False
            self.dirty = True
            self.revision += 1
            self._log(f"Manual {mode} edit added to {scope_label} ({'both pols' if len(targets) == 2 else f'pol {pol}'})", "ready", False)
        self.schedule_spectrum()

    def edit_selected(self, payload):
        with self.lock:
            beam = self.selected_beam if self.view_mode == "single" else None
            if (self.aggregate is None or self.single_loading or self.group.key != payload["group"]
                    or beam != payload["beam"] or self.revision != payload["revision"]):
                raise ValueError("标注或视图已更新，请重新选中区域")
            ref = payload["region"]
            pol = ref["pol"]
            direction = payload["operation"]
            if pol not in (0, 1) or direction not in ("left", "right", "up", "down", "delete"):
                raise ValueError("无效的区域操作")
            if ref not in list(visible_regions(self.document, pol, beam)):
                raise ValueError("所选区域已改变")
            geometry, kind = ref["geometry"], ref["kind"]
            replacement = None if direction == "delete" else translate_region(
                kind, geometry, direction, self.frequency, len(self.mjd))
            if replacement == geometry:
                return ref
            targets = [ref]
            if payload.get("both"):
                # A counterpart must be the same geometry and authorship (private or common).
                matches = [r for r in visible_regions(self.document, 1-pol, beam)
                           if r["kind"] == kind and r["geometry"] == geometry
                           and (r["scope"] == "private") == (ref["scope"] == "private")]
                if len(matches) > 1:
                    raise ValueError("另一偏振存在多个相同区域，请关闭双偏振后分别编辑")
                targets.extend(matches)
            self._push_undo()
            # Shared entries of both polarizations live in one indexed list.
            for target in sorted(targets, key=lambda r: r["index"], reverse=True):
                dest = change_region(self.document, target, beam, replacement)
                if target is ref:
                    scope = dest
            normalize_document(self.document)
            self.document.done = False
            self.dirty = True
            self.revision += 1
            self._log(f"{beam or 'Mean'} · {direction} · Pol " + ", ".join(str(r["pol"]) for r in targets))
            selection = None
            if replacement is not None:
                for r in visible_regions(self.document, pol, beam):
                    if r["scope"] == scope and r["kind"] == kind:
                        g = r["geometry"]
                        if g == replacement or (kind != "boxes" and g[0] <= replacement[0] and g[1] >= replacement[1]):
                            selection = r
                            break
        self.schedule_spectrum()
        return selection

    def set_quality_label(self, group_key: str, beam: str, label: int) -> None:
        label = validate_quality_label(label)
        with self.lock:
            if self.aggregate is None or group_key != self.group.key:
                raise ValueError("当前 nfile 已改变或尚未就绪")
            if beam not in self.group.beams or (self.view_mode == "single" and self.selected_beam != beam):
                raise ValueError("请选择当前 nfile 中的目标 beam")
            if self.document.beam_quality_labels.get(beam, 0) == label:
                return
            self._push_undo()
            self.document.beam_quality_labels[beam] = label
            self.document.done = False
            self.dirty = True
            self.revision += 1
            self._log(f"{self.group.serial} / {beam} 文件质量标签改为 {label}（待保存）")

    def save_summary(self) -> dict[str, object]:
        with self.lock:
            return mask_document_region_summary(copy.deepcopy(self.document))

    def undo(self) -> None:
        with self.lock:
            if not self.undo_stack:
                raise ValueError("Nothing to undo")
            self.document = self.undo_stack.pop()
            self.dirty = True
            self.revision += 1
            self._log("Undid the last manual edit", "ready", False)
        self.schedule_spectrum()

    def checked_targets(self, directory):
        directory = Path(directory).resolve()
        directory.relative_to(self.save_root)
        paths = [mask_path(directory, self.group), *(beam_mask_path(directory, item) for item in self.group.files)]
        for target in paths:
            for path in (target, target.with_suffix(target.suffix + ".tmp")):
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    raise ValueError(f"不是常规标注文件: {path}")
                path.resolve().relative_to(self.save_root)
        return paths

    @staticmethod
    def signature(path):
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

    def read_saved(self, directory):
        path, *beams = self.checked_targets(directory)
        if not path.exists() and any(item.exists() for item in beams):
            raise ValueError("只有 NPZ，没有记录 Mean/beam 区域的原始 JSON；请选择完整目录以免覆盖")
        doc = load_mask_document(path, self.group)
        self.disk_signature = self.signature(path)
        self.saved_annotations_loaded = self.disk_signature is not None
        return doc

    def choose_directory(self, value):
        text = str(value).strip()
        dest = (self.save_root / text).resolve() if text else self.default_dir
        if not dest.is_relative_to(self.save_root) or dest == self.save_root or (dest.exists() and not dest.is_dir()):
            raise ValueError(f"请选择 {self.save_root} 下的标注子目录")
        if dest == self.args.mask_dir:
            return
        path, *beams = self.checked_targets(dest)
        if path.exists():
            if self.dirty:
                raise ValueError("目标已有标注，请先保存当前修改或恢复已保存版本")
            doc = self.read_saved(dest)
            doc.auto_mask_files = self.aggregate.auto_mask_files
            self.document = doc
            self.undo_stack.clear()
            self.dirty = False
        else:
            if any(p.exists() for p in beams):
                raise ValueError("目标仅有 NPZ，不能覆盖；请选择含标注 JSON 的目录")
            self.disk_signature = None
            self.saved_annotations_loaded = False
            self.dirty = True
        self.args.mask_dir = dest
        self.last_saved = ""
        self.revision += 1
        self.schedule_spectrum()

    def clear_beam(self, key, beam):
        if self.view_mode != 'single' or self.selected_beam != beam or self.group.key != key:
            raise ValueError("beam/nfile 已改变，请重新选择")
        self._push_undo()
        self.document.beam_polarizations[beam] = [PolarizationMask(), PolarizationMask()]
        self.document.done = False
        self.dirty = True
        self.revision += 1
        self._log(f"已清空 {key} / {beam} 专属标注（尚未保存）", "ready", False)
        self.schedule_spectrum()

    def revert(self) -> None:
        with self.lock:
            self.document = self.read_saved(self.args.mask_dir)
            if self.aggregate is not None:
                self.document.auto_mask_files = self.aggregate.auto_mask_files
            self.undo_stack.clear()
            self.dirty = False
            self.revision += 1
            self._log("Reverted to the saved manual mask", "ready", False)
        self.schedule_spectrum()

    async def save(self) -> list[str]:
        with self.lock:
            if self.aggregate is None:
                raise ValueError("No loaded data")
            target = self.checked_targets(self.args.mask_dir)[0]
            if self.signature(target) != self.disk_signature:
                raise ValueError("磁盘标注已更改，请重新读取后再补充")
            document = copy.deepcopy(self.document)
            document.done = True
            document.auto_mask_files = self.aggregate.auto_mask_files
            group = self.group
            frequency = self.frequency.copy()
            mjd = self.mjd.copy()
            self._log("Saving manual JSON and 19 per-beam NPZ products", "saving", True)
        json_target = mask_path(self.args.mask_dir, group)

        def write() -> list[Path]:
            save_mask_document(json_target, document)
            self.disk_signature = self.signature(json_target)
            return save_beam_mask_products(self.args.mask_dir, group=group, frequency_mhz=frequency, mjd=mjd, document=document, json_path=json_target, native_record_counts=getattr(self, "native_record_counts", None),
                progress=lambda done, total: self._log(f"Saved NPZ ({done}/{total})"))

        try:
            paths = await asyncio.get_running_loop().run_in_executor(self.executor, write)
            with self.lock:
                self.document = document
                self.dirty = False
                self.revision += 1
                self.last_saved = str(json_target)
                self.disk_signature = self.signature(json_target)
                self._log(f"Saved {json_target} + {len(paths)} beam NPZ files", "ready", False)
            return [str(json_target), *map(str, paths)]
        except Exception as error:
            self.dirty = True
            self._log(f"SAVE ERROR: {error}; 请检查输出目录后重试", "ready", False)
            raise

    def _masked_beam_means(self, group, load_token, document, medians, cached):
        # Common exclusions apply to every beam equally and are handled on
        # the finished grid. Only per-beam edits require new sample counts.
        layers = {}
        for beam in group.beams:
            pols = additional_beam_layers(document, beam)
            if any(pol.has_regions for pol in pols):
                layers[beam] = pols
        if not layers:
            return None
        if cached is not None and layers == cached[0]:
            return cached

        def report_progress(message):
            if load_token != self.load_token or not self.apply_manual_mean:
                raise RuntimeError("Mean 预览已取消")
            self._log(message)

        filtered = load_beam_averaged_tod_with_auto_masks(
            group, AutoMaskDirectories(self.args.one_channel_dir, self.args.sat1380_dir),
            block_records=self.args.block_records, require_all_masks=self.args.require_all_auto_masks,
            allow_short_tail=True, beam_manual_layers=layers, progress=report_progress,
        )
        for pol, median in enumerate(medians):
            filtered.raw_mean[:, :, pol] -= median
            filtered.auto_masked_mean[:, :, pol] -= median
        return layers, filtered.raw_mean, filtered.auto_masked_mean

    def set_manual_mean(self, group_key: str, enabled: bool) -> None:
        with self.lock:
            if self.group.key != group_key or self.view_mode != "mean" or self.aggregate is None:
                raise ValueError("此开关用于当前 nfile 的 19-beam Mean 视图")
            if type(enabled) is not bool:
                raise ValueError("Expected a boolean mask setting")
            if enabled == self.apply_manual_mean:
                return
            self.apply_manual_mean = enabled
            self.manual_display = None
            self.manual_mean_epoch += 1
            self.image_cache.clear()
            self.spectra = {}
            self.profiles = {}
            self.spectrum_revision += 1
            self._log("正在应用手动 mask 到 19-beam Mean" if enabled else "已关闭 Mean 手动 mask")
        self.schedule_spectrum()

    def schedule_spectrum(self) -> None:
        with self.lock:
            if self.aggregate is None:
                return
            # One driver owns at most one queued/running calculation. Edits
            # arriving meanwhile replace its next request rather than adding
            # another full-array calculation to the data executor.
            if self.apply_manual_mean:
                self.manual_display = None
            self._spectrum_request_token += 1
            if self._spectrum_task is not None and not self._spectrum_task.done():
                return

        async def calculate_latest() -> None:
            try:
                while True:
                    with self.lock:
                        token = self._spectrum_request_token
                    await asyncio.sleep(0.18)
                    with self.lock:
                        if self.aggregate is None:
                            return
                        if token != self._spectrum_request_token:
                            continue
                        aggregate = self.aggregate
                        load_token = self.load_token
                        document = copy.deepcopy(self.document)
                        frequency = self.frequency
                        single = self.single
                        group = self.group
                        apply_manual = self.apply_manual_mean
                        cached = self.manual_beam_cache
                        medians = tuple(self.local_medians)

                    def calculate_all():
                        # Loading/saving can occupy the executor during the
                        # debounce. Skip obsolete work before touching arrays.
                        with self.lock:
                            if (
                                token != self._spectrum_request_token
                                or aggregate is not self.aggregate
                                or load_token != self.load_token
                            ):
                                return None
                        raw, clean = aggregate.raw_mean, aggregate.auto_masked_mean
                        beam_cache = cached
                        common = [None, None]
                        if apply_manual:
                            beam_cache = self._masked_beam_means(group, load_token, document, medians, cached)
                            if beam_cache is not None:
                                _, raw, clean = beam_cache
                            for pol, layer in enumerate(document.polarizations):
                                if layer.has_regions:
                                    common[pol] = build_mask(frequency, len(raw), document, pol)
                        display = (raw, clean, common) if apply_manual else None
                        mean_result = {
                            False: masked_time_average(raw, frequency, document, include_profile=True),
                            True: masked_time_average(clean, frequency, document, include_profile=True),
                        }
                        single_result = None
                        if single is not None:
                            single_result = {
                                False: masked_time_average(
                                    single.raw, frequency, document, beam=single.beam, include_profile=True,
                                ),
                                True: masked_time_average(
                                    single.raw, frequency, document,
                                    additional_mask=single.union_mask, beam=single.beam, include_profile=True,
                                ),
                            }
                        return mean_result, single_result, display, beam_cache

                    try:
                        result = await asyncio.get_running_loop().run_in_executor(self.executor, calculate_all)
                    except Exception as error:
                        if token != self._spectrum_request_token or load_token != self.load_token:
                            continue
                        if not apply_manual:
                            raise
                        self.set_manual_mean(group.key, False)
                        self._log(f"手动 mask 均值计算失败，已恢复默认均值：{error}")
                        continue
                    with self.lock:
                        if self.aggregate is None:
                            return
                        if (
                            result is None
                            or token != self._spectrum_request_token
                            or aggregate is not self.aggregate
                            or load_token != self.load_token
                        ):
                            continue
                        mean_result, single_result, display, self.manual_beam_cache = result
                        self.manual_display = display
                        if display is not None:
                            self.manual_mean_epoch += 1
                            self.image_cache.clear()
                        self.spectra = {k:v[0] for k,v in mean_result.items()}
                        self.profiles = {("mean", k):v[1] for k,v in mean_result.items()}
                        if single is self.single and single_result is not None:
                            self.single_spectra = {k:v[0] for k,v in single_result.items()}
                            self.profiles.update({(single.beam,k):v[1] for k,v in single_result.items()})
                        # Save changes the UI/status revision but not the
                        # numerical mask content. It must not invalidate this
                        # calculation without requesting a replacement.
                        self.spectrum_content_revision = token
                        self.spectrum_revision += 1
                        return
            except Exception as error:
                self._log(f"SPECTRUM ERROR: {error}")
                traceback.print_exc()
            finally:
                with self.lock:
                    self._spectrum_task = None

        self._spectrum_task = asyncio.create_task(calculate_latest())

    def spectrum_payload(
        self,
        apply_auto: bool,
        view_mode: str = "mean",
        beam: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            view_mode = str(view_mode).lower()
            empty = np.empty((0, 2), dtype=np.float64)
            mean = getattr(self, "spectra", {}).get(bool(apply_auto), empty)
            mean_medians = getattr(self, "local_medians", [0.0, 0.0])
            if view_mode == "single":
                requested_beam = str(beam or self.selected_beam).upper()
                if self.single is None or self.single.beam != requested_beam:
                    selected = empty
                    medians = [0.0, 0.0]
                else:
                    selected = self.single_spectra[bool(apply_auto)]
                    medians = self.single_medians
                view_label = requested_beam
            else:
                selected = mean
                medians = mean_medians
                view_mode = "mean"
                view_label = "19-beam Mean"

            def serialized_pol(values: np.ndarray, offsets: list[float], pol: int, size=None) -> list[float | None]:
                if not len(self.frequency) or values.shape != (len(self.frequency) if size is None else size, 2):
                    return []
                restored = values[:, pol] + offsets[pol]
                return [float(value) if np.isfinite(value) else None for value in restored]

            times = getattr(self, "mjd", np.empty(0))
            if view_mode == "single":
                if self.single is None or self.single.beam != requested_beam:
                    times = np.empty(0)
                else:
                    count = getattr(self, "native_record_counts", {}).get(requested_beam, len(times))
                    times = getattr(self.single, "mjd", times)[:count]
            seconds = (times - times[0]) * 86400.0 if len(times) else times
            payload = {
                "revision": self.spectrum_revision,
                "content_revision": getattr(self, "spectrum_content_revision", 0),
                "group_key": self.group.key if getattr(self, "groups", None) else None,
                "apply_auto": bool(apply_auto),
                "view_mode": view_mode,
                "view_label": view_label,
                # Keep every channel: viewport-only zoom is performed locally
                # and must not permanently omit narrow RFI or NaN gaps.
                "frequency": self.frequency.tolist(),
                "elapsed_seconds": [float(v) if np.isfinite(v) else None for v in seconds],
                "pol0": serialized_pol(selected, medians, 0),
                "pol1": serialized_pol(selected, medians, 1),
            }
            profile = getattr(self, "profiles", {}).get((view_label if view_mode == "single" else "mean", bool(apply_auto)),empty)
            payload["time_profile"] = [serialized_pol(profile, medians, pol, len(self.mjd)) for pol in (0,1)] if len(profile) and len(selected) else [[],[]]
            payload["selected_ready"] = bool(payload["pol0"])
            if view_mode == "single":
                payload["mean_pol0"] = serialized_pol(mean, mean_medians, 0)
                payload["mean_pol1"] = serialized_pol(mean, mean_medians, 1)
                payload["mean_ready"] = bool(payload["mean_pol0"])
                payload["mean_scope"] = "global_manual_only"
            return payload

    def extract_spectrum(self, params: dict[str, str]) -> dict[str, Any]:
        """Extract from the same in-memory grid and masks as the full spectrum."""
        first, stop, left, right = (int(params[k]) for k in ("first", "stop", "left", "right"))
        auto = bool(int(params["apply_auto"]))
        with self.lock:
            if (self.aggregate is None or self.group.key != params["group"]
                    or self.view_mode != params["view_mode"] or self.busy
                    or self.spectrum_revision != int(params["revision"])):
                raise ValueError("视图已更新")
            if not (0 <= first < stop <= len(self.mjd) and 0 <= left < right <= len(self.frequency)):
                raise ValueError("选区超出数据范围")
            beam = None
            extra = None
            if self.view_mode == "single":
                beam = params["beam"]
                if self.single is None or self.single.beam != beam:
                    raise ValueError("beam 已切换")
                grid = self.single.raw
                offsets = self.single_medians
                if auto:
                    extra = self.single.union_mask[first:stop, left:right]
            else:
                raw, clean = self.aggregate.raw_mean, self.aggregate.auto_masked_mean
                if self.apply_manual_mean:
                    if self.manual_display is None:
                        raise ValueError("正在更新手动 mask 均值")
                    raw, clean, _ = self.manual_display
                grid = clean if auto else raw
                offsets = self.local_medians
            frequency = self.frequency[left:right]
            document = copy.deepcopy(self.document)
        result = masked_time_average(grid[first:stop, left:right], frequency, document,
                                     additional_mask=extra, beam=beam, record_offset=first)
        result += offsets
        return {f"pol{pol}": [float(v) if np.isfinite(v) else None for v in result[:, pol]]
                for pol in (0, 1)}

    def render(
        self, params: dict[str, Any]
    ) -> tuple[bytes, float, float, float, float]:
        with self.lock:
            if self.aggregate is None:
                raise ValueError("Data are still loading")
            pol = int(params["pol"])
            f0, f1 = sorted((float(params["f0"]), float(params["f1"])))
            t0, t1 = sorted((float(params["t0"]), float(params["t1"])))
            x0 = max(0, int(np.searchsorted(self.frequency, f0, side="left")))
            x1 = min(len(self.frequency), int(np.searchsorted(self.frequency, f1, side="right")))
            y0, y1 = max(0, int(np.floor(t0))), min(len(self.mjd), int(np.ceil(t1)))
            x1, y1 = max(x0 + 1, x1), max(y0 + 1, y1)
            apply_auto = bool(int(params.get("apply_auto", 1)))
            show_auto = bool(int(params.get("show_auto", 1)))
            width, height = int(params.get("width", 1000)), int(params.get("height", 300))
            contrast = int(params.get("contrast", 0)) % 4
            auto_width = max(0, min(int(params.get("auto_width", 1)), 4))
            vmin = float(params["vmin"]) if "vmin" in params else None
            vmax = float(params["vmax"]) if "vmax" in params else None
            view_mode = str(params.get("view_mode", "mean")).lower()
            beam = str(params.get("beam", self.selected_beam)).upper()
            if view_mode == "single":
                if self.single is None or self.single.beam != beam:
                    raise ValueError(f"Single beam {beam} is not loaded")
                values = self.single.raw[:, :, pol]
                value_mask = self.single.union_mask[:, :, pol] if apply_auto else None
                auto = self.single.union_mask[:, :, pol] if show_auto else None
                auto_total_beams = 1
            else:
                view_mode = "mean"
                beam = ""
                values = self.aggregate.auto_masked_mean[:, :, pol] if apply_auto else self.aggregate.raw_mean[:, :, pol]
                value_mask = None
                if self.apply_manual_mean:
                    if self.manual_display is None:
                        raise ValueError("正在计算手动 mask 均值")
                    raw, clean, common = self.manual_display
                    values = (clean if apply_auto else raw)[:, :, pol]
                    value_mask = common[pol]
                auto = self.aggregate.union_flagged_beam_count[:, :, pol] if show_auto else None
                auto_total_beams = 19
            key = (self.revision, self.manual_mean_epoch, view_mode, beam, pol, x0, x1, y0, y1, width, height, apply_auto, show_auto, contrast, auto_width, vmin, vmax)
            cached = self.image_cache.get(key)
            if cached is not None:
                return cached
        result = render_view_image(
            values,
            auto,
            y0=y0,
            y1=y1,
            x0=x0,
            x1=x1,
            width=width,
            height=height,
            contrast=contrast,
            auto_width=auto_width,
            value_mask=value_mask,
            auto_total_beams=auto_total_beams,
            vmin=vmin,
            vmax=vmax,
        )
        with self.lock:
            if len(self.image_cache) >= 20:
                self.image_cache.pop(next(iter(self.image_cache)))
            self.image_cache[key] = result
        return result


class BaseHandler(tornado.web.RequestHandler):
    @property
    def state(self) -> NativeMaskState:
        return self.settings["mask_state"]

    def write_json(self, value: Any, status: int = 200) -> None:
        self.set_status(status)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.write(json.dumps(value, allow_nan=True))


class IndexHandler(BaseHandler):
    def get(self) -> None:
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.set_header("Cache-Control", "no-store, max-age=0")
        self.write(self.settings["ui_html"])


class StateHandler(BaseHandler):
    def get(self) -> None:
        self.write_json(self.state.public_state())


class SpectrumHandler(BaseHandler):
    def get(self) -> None:
        self.write_json(
            self.state.spectrum_payload(
                bool(int(self.get_argument("apply_auto", "1"))),
                self.get_argument("view_mode", "mean"),
                self.get_argument("beam", None),
            )
        )


class ExtractSpectrumHandler(BaseHandler):
    async def get(self) -> None:
        params = {k: self.get_argument(k) for k in self.request.arguments}
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                self.state.executor, self.state.extract_spectrum, params)
        except (KeyError, ValueError) as error:
            self.write_json({"error": str(error)}, 409)
            return
        self.set_header("Cache-Control", "no-store")
        self.write_json(result)


class ViewHandler(BaseHandler):
    async def get(self) -> None:
        try:
            data, low, high, auto_low, auto_high = await asyncio.get_running_loop().run_in_executor(self.state.render_executor, self.state.render, {key: self.get_argument(key) for key in self.request.arguments})
            self.set_header("Content-Type", "image/jpeg")
            self.set_header("Cache-Control", "no-store")
            self.set_header("X-Color-Low", f"{low:.12g}")
            self.set_header("X-Color-High", f"{high:.12g}")
            self.set_header("X-Auto-Color-Low", f"{auto_low:.12g}")
            self.set_header("X-Auto-Color-High", f"{auto_high:.12g}")
            self.write(data)
        except Exception as error:
            self.send_error(503, reason=str(error))


class ActionHandler(BaseHandler):
    async def post(self) -> None:
        try:
            payload = json.loads(self.request.body or b"{}")
            if self.request.headers.get("Origin") not in (None,"http://"+self.request.host) or not self.request.headers.get("Content-Type","").startswith("application/json"):
                raise ValueError("无效的请求来源")
            action = payload.get("action")
            if self.state.busy:
                raise ValueError("当前正在加载或保存，请稍后重试")
            result: dict[str, Any] = {}
            if action == "edit":
                self.state.edit(payload)
            elif action == "edit_selected":
                result["selection"] = self.state.edit_selected(payload)
            elif action == "quality_label":
                self.state.set_quality_label(payload["group"], payload["beam"], payload["label"])
            elif action == "directory":
                self.state.choose_directory(payload["path"])
            elif action == "saved_info":
                path = self.state.checked_targets(self.state.args.mask_dir)[0]
                result.update(path=str(path), saved=asdict(load_mask_document(path,self.state.group)) if path.is_file() else None)
            elif action == "clear_beam":
                self.state.clear_beam(payload["group"],payload["beam"])
            elif action == "undo":
                self.state.undo()
            elif action == "revert":
                self.state.revert()
            elif action == "save":
                result["paths"] = await self.state.save()
            elif action == "save_summary":
                result["summary"] = self.state.save_summary()
            elif action == "manual_mean":
                self.state.set_manual_mean(payload["group"], payload["enabled"])
            elif action == "set_view":
                await self.state.set_view(
                    str(payload.get("view_mode", "mean")),
                    payload.get("beam"),
                )
            elif action in {"previous", "next", "load"}:
                if action == "previous":
                    index = self.state.index - 1
                elif action == "next":
                    index = self.state.index + 1
                else:
                    index = int(payload["index"])
                if self.state.dirty or not 0 <= index < len(self.state.groups):
                    raise ValueError("有未保存标记或条目越界")
                asyncio.create_task(self.state.load(index))
            else:
                raise ValueError(f"Unknown action: {action!r}")
            result["state"] = self.state.public_state()
            self.write_json(result)
        except Exception as error:
            self.write_json({"error": str(error), "state": self.state.public_state()}, 400)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", help="nfile, group key, or SCAN:NFILE")
    catalog = Path(__file__).resolve().parents[2] / "datapath_file_stats/swr_file_counts_selected_regions.csv"
    parser.add_argument("--idrift-catalog", type=Path, default=catalog if catalog.is_file() else None,
                        help="CSV with idrift, source_name, obsdate columns")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--save-root", type=Path, help="Allowed parent of manual mask directories")
    parser.add_argument("--one-channel-dir", type=Path)
    parser.add_argument("--sat1380-dir", type=Path)
    parser.add_argument("--require-all-auto-masks", action="store_true")
    parser.add_argument("--block-records", type=int, default=64)
    parser.add_argument("--port", type=int, default=8992)
    parser.add_argument("--address", default="127.0.0.1")
    parser.add_argument("--ui-html", type=Path, default=Path(__file__).with_name("crafts_tod_native_ui.html"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state = NativeMaskState(args)
    app = tornado.web.Application(
        [(r"/", IndexHandler), (r"/api/state", StateHandler), (r"/api/spectrum", SpectrumHandler), (r"/api/extract", ExtractSpectrumHandler), (r"/api/view.jpg", ViewHandler), (r"/api/action", ActionHandler)],
        mask_state=state,
        ui_html=args.ui_html.read_text(encoding="utf-8"),
        compress_response=True,
    )
    app.listen(args.port, address=args.address)
    print(f"Native UI listening on http://{args.address}:{args.port}/", flush=True)
    asyncio.get_event_loop().create_task(state.load())
    tornado.ioloop.IOLoop.current().start()


if __name__ == "__main__":
    main()
