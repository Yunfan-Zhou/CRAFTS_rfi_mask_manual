"""Strict I/O contract for per-beam, manual-only CRAFTS RFI masks."""

from __future__ import annotations

from pathlib import Path
import re
import hashlib

import numpy as np


MANUAL_RFI_MASK_SCHEMA_VERSION = "CRAFTS_MANUAL_RFI_MASK_V1"
MANUAL_RFI_DOCUMENT_FORMAT = "crafts-tod-manual-mask-v2"
MANUAL_RFI_FLAG = np.uint8(1)
MANUAL_RFI_MASK_ROLE = "manual_rfi_science_bad"


def calibrated_t_stem(processed_fits: str | Path) -> str:
    """Map any downstream ``*_T_*`` product to its calibrated ``*_T`` stem."""
    stem = Path(processed_fits).stem
    match = re.match(r"^(.*_W_\d{4}_T)(?:_.*)?$", stem)
    if match is None:
        raise ValueError(f"Cannot derive calibrated _T stem from {processed_fits}")
    return match.group(1)


def expected_stage_manual_rfi_mask(
    processed_fits: str | Path,
    mask_directory: str | Path,
) -> Path:
    return Path(mask_directory) / (
        calibrated_t_stem(processed_fits) + "_manual_rfi_mask.npz"
    )


def _matching_frequency_slice(parent: np.ndarray, child: np.ndarray) -> slice:
    """Locate an exact contiguous child grid inside its calibrated parent grid."""
    if child.ndim != 1 or parent.ndim != 1 or child.size > parent.size:
        raise ValueError("Manual-mask and requested frequency axes are incompatible")
    candidates = np.flatnonzero(parent == child[0])
    for start in candidates:
        stop = int(start) + child.size
        if stop <= parent.size and np.array_equal(parent[int(start):stop], child):
            return slice(int(start), stop)
    raise ValueError("Requested frequency grid is not an exact contiguous manual-mask subset")


def load_manual_rfi_mask(
    mask_path: str | Path,
    input_path: str | Path,
    freq: np.ndarray,
    mjd: np.ndarray,
    flux_shape: tuple[int, ...],
    *, review_stage: str = "T",
) -> tuple[np.ndarray, dict[str, object]]:
    """Load a full-band or exact-subband manual mask without automatic masks."""
    mask_path = Path(mask_path)
    with np.load(mask_path, allow_pickle=False) as product:
        required = {
            "mask", "freq", "mjd", "axis_order", "processing_mode",
            "science_data_modified", "mask_role", "flag_manual", "input_file",
            "beam", "scan_name", "window", "nfile", "reviewed_clean",
            "manual_sample_count", "manual_counts_by_pol", "source_json",
            "source_json_sha256", "format", "schema_version",
        }
        missing = sorted(required.difference(product.files))
        if missing:
            raise ValueError(f"Manual RFI mask {mask_path} is missing keys {missing}")
        mask = np.asarray(product["mask"])
        mask_freq = np.asarray(product["freq"], dtype=float)
        mask_mjd = np.asarray(product["mjd"], dtype=float)
        axis_order = str(np.asarray(product["axis_order"]).item())
        processing_mode = str(np.asarray(product["processing_mode"]).item())
        science_data_modified = bool(
            np.asarray(product["science_data_modified"]).item()
        )
        mask_role = str(np.asarray(product["mask_role"]).item())
        flag_manual = int(np.asarray(product["flag_manual"]).item())
        mask_input_file = str(np.asarray(product["input_file"]).item())
        beam = str(np.asarray(product["beam"]).item())
        scan_name = str(np.asarray(product["scan_name"]).item())
        window = str(np.asarray(product["window"]).item())
        nfile = str(np.asarray(product["nfile"]).item())
        reviewed_clean = bool(np.asarray(product["reviewed_clean"]).item())
        declared_count = int(np.asarray(product["manual_sample_count"]).item())
        declared_counts_by_pol = np.asarray(
            product["manual_counts_by_pol"], dtype=np.int64
        )
        source_json = str(np.asarray(product["source_json"]).item())
        source_json_sha256 = str(
            np.asarray(product["source_json_sha256"]).item()
        )
        schema_version = str(np.asarray(product["schema_version"]).item())
        document_format = str(np.asarray(product["format"]).item())
        if review_stage != "T":
            if review_stage not in ("SWR","BPR") or not {
                "stage","native_input_file","stage_identity","input_sha256"
            }.issubset(product.files):
                raise ValueError(f"Missing stage identity. Reopen and save the review for {mask_path}")
            stage = str(product["stage"].item())
            digest = str(product["input_sha256"].item())
            group_digest = str(product["stage_identity"].item())
            if (stage != review_stage or not re.fullmatch("[0-9a-f]{64}",group_digest)
                    or str(product["native_input_file"].item()) != calibrated_t_stem(input_path)+".fits"):
                raise ValueError(f"Incorrect stage or T lineage: {mask_path}")

    if mask.ndim != 3 or mask.dtype != np.uint8:
        raise ValueError(f"Manual RFI mask must be uint8 time/freq/pol: {mask_path}")
    if np.any((mask != 0) & (mask != MANUAL_RFI_FLAG)):
        raise ValueError(f"Manual RFI mask contains values outside {{0,1}}: {mask_path}")
    if axis_order != "time, frequency, polarization":
        raise ValueError(f"Unexpected manual RFI axis order: {axis_order}")
    if processing_mode != "mask_only" or science_data_modified:
        raise ValueError(f"Manual RFI product is not mask-only: {mask_path}")
    if mask_role != MANUAL_RFI_MASK_ROLE or flag_manual != int(MANUAL_RFI_FLAG):
        raise ValueError(f"Unexpected manual RFI role/flag: {mask_path}")
    expected_schema = (MANUAL_RFI_MASK_SCHEMA_VERSION if review_stage=="T"
                       else "CRAFTS_MANUAL_RFI_STAGE_MASK_V1")
    if schema_version != expected_schema:
        raise ValueError(f"Unsupported manual RFI schema {schema_version!r}: {mask_path}")
    if document_format != MANUAL_RFI_DOCUMENT_FORMAT:
        raise ValueError(f"Unsupported manual edit format {document_format!r}: {mask_path}")
    if not source_json or re.fullmatch(r"[0-9a-f]{64}", source_json_sha256) is None:
        raise ValueError(f"Manual-mask JSON provenance is invalid: {mask_path}")
    expected_input_file = calibrated_t_stem(input_path) + ".fits"
    if review_stage != "T":
        suffix = "_swr" if review_stage=="SWR" else "_swr_bpr"
        actual = Path(input_path).with_name(calibrated_t_stem(input_path)+suffix+".fits")
        if mask_input_file != actual.name or digest != stage_digest(actual):
            raise ValueError(f"Stage input changed since {review_stage} review: {actual}")
    elif mask_input_file != expected_input_file:
        raise ValueError(
            f"Manual mask input {mask_input_file!r} does not match {expected_input_file!r}"
        )
    input_match = re.fullmatch(
        r"(?P<scan>.+)_arcdrift-(?P<beam>M\d{2})_(?P<window>[^_]+)_"
        r"(?P<nfile>\d{4})_T\.fits",
        expected_input_file,
    )
    if input_match is None or beam != input_match.group("beam"):
        raise ValueError(f"Manual mask beam provenance mismatch: {mask_path}")
    if scan_name != input_match.group("scan") or window != input_match.group("window"):
        raise ValueError(f"Manual mask scan/window provenance mismatch: {mask_path}")
    if nfile != input_match.group("nfile"):
        raise ValueError(f"Manual mask nfile provenance mismatch: {mask_path}")
    if mask.shape[0] != mask_mjd.size or mask.shape[1] != mask_freq.size:
        raise ValueError(f"Manual mask axes do not match its array shape: {mask_path}")
    if not np.array_equal(mask_mjd, np.asarray(mjd, dtype=float)):
        raise ValueError(f"Manual mask MJD grid mismatch: {mask_path}")
    target_freq = np.asarray(freq, dtype=float)
    frequency_slice = _matching_frequency_slice(mask_freq, target_freq)
    selected = mask[:, frequency_slice, :]
    if selected.shape != tuple(flux_shape):
        raise ValueError(
            f"Manual mask selected shape {selected.shape} does not match FLUX {tuple(flux_shape)}"
        )
    actual_count = int(np.count_nonzero(mask))
    actual_counts_by_pol = np.asarray(
        [np.count_nonzero(mask[:, :, pol]) for pol in range(mask.shape[2])],
        dtype=np.int64,
    )
    if declared_counts_by_pol.shape != (mask.shape[2],) or not np.array_equal(
        declared_counts_by_pol, actual_counts_by_pol
    ):
        raise ValueError(f"Manual mask polarization counts are inconsistent: {mask_path}")
    if actual_count != declared_count or reviewed_clean != (actual_count == 0):
        raise ValueError(f"Manual mask review/count metadata is inconsistent: {mask_path}")
    return selected != 0, {
        "source": "manual_rfi",
        "schema_version": schema_version,
        **({"stage":review_stage,"input_sha256":digest} if review_stage!="T" else {}),
        "mask_file": str(mask_path.resolve()),
        "source_input_file": mask_input_file,
        "beam": beam,
        "nfile": nfile,
        "reviewed_clean": reviewed_clean,
        "source_json": source_json,
        "source_json_sha256": source_json_sha256,
        "full_band_manual_sample_count": actual_count,
        "selected_manual_sample_count": int(np.count_nonzero(selected)),
    }


def stage_digest(path):
    """Bind exact FITS bytes, including calibration lineage and units."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()
