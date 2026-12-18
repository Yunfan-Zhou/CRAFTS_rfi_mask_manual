"""Safe, bounded export helpers for production scientific diagnostic figures.

The helper keeps scientific content unchanged.  It only controls raster
rendering, removes an unnecessary alpha channel from opaque figures, and
checks the delivered file after compression.  Diagnostic PNGs target 2 MiB
and have a hard 5 MiB limit.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import warnings


SOFT_LIMIT_BYTES = 2 * 1024 * 1024
HARD_LIMIT_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_PIXELS = 4_000_000
DEFAULT_DPI = 120


class DiagnosticFigureSizeError(RuntimeError):
    """Raised when a diagnostic PNG cannot meet the hard size limit."""


def _bounded_dpi(fig, requested_dpi: float | None, max_pixels: int) -> float:
    dpi = float(requested_dpi or getattr(fig, "dpi", DEFAULT_DPI) or DEFAULT_DPI)
    width, height = [float(value) for value in fig.get_size_inches()]
    if width <= 0 or height <= 0:
        return dpi
    pixel_limit_dpi = (float(max_pixels) / (width * height)) ** 0.5
    return max(1.0, min(dpi, pixel_limit_dpi))


def _write_png(fig, path: Path, dpi: float, savefig_kwargs: dict) -> None:
    kwargs = dict(savefig_kwargs)
    kwargs.setdefault("facecolor", "white")
    kwargs.setdefault("edgecolor", "white")
    kwargs.setdefault("transparent", False)
    fig.savefig(path, dpi=dpi, **kwargs)

    # Pillow is a normal Matplotlib-adjacent dependency in the project.  Keep
    # a fallback for lightweight environments, while still enforcing bytes.
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - project environments include Pillow
        return
    with Image.open(path) as image:
        image.convert("RGB").save(path, format="PNG", optimize=True, compress_level=9)


def save_diagnostic_png(
    fig,
    output_path: str | os.PathLike[str],
    *,
    dpi: float | None = DEFAULT_DPI,
    soft_limit_bytes: int = SOFT_LIMIT_BYTES,
    hard_limit_bytes: int = HARD_LIMIT_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    bbox_inches=None,
    **savefig_kwargs,
) -> dict[str, object]:
    """Save an opaque optimized PNG under the project diagnostic budget.

    The requested DPI is used first, subject to ``max_pixels``.  If the
    output is above the soft limit, the figure is rendered again at lower DPI
    values.  The best bounded result is retained; an output above the hard
    limit raises ``DiagnosticFigureSizeError`` and is not published.
    """
    output = Path(output_path)
    if output.suffix.lower() != ".png":
        raise ValueError(f"diagnostic export must use a .png path: {output}")
    if soft_limit_bytes <= 0 or hard_limit_bytes < soft_limit_bytes:
        raise ValueError("invalid diagnostic PNG size limits")

    output.parent.mkdir(parents=True, exist_ok=True)
    if bbox_inches is not None:
        savefig_kwargs.setdefault("bbox_inches", bbox_inches)

    initial_dpi = _bounded_dpi(fig, dpi, max_pixels)
    candidate_dpis = []
    for factor in (1.0, 0.85, 0.70, 0.55, 0.40, 0.30):
        candidate = max(1.0, initial_dpi * factor)
        if not candidate_dpis or abs(candidate - candidate_dpis[-1]) > 1e-9:
            candidate_dpis.append(candidate)

    best_path = None
    best_size = None
    used_dpi = None
    with tempfile.TemporaryDirectory(prefix=".diagnostic_png_", dir=output.parent) as temp_dir:
        for candidate_dpi in candidate_dpis:
            candidate_path = Path(temp_dir) / "figure.png"
            _write_png(fig, candidate_path, candidate_dpi, savefig_kwargs)
            size = candidate_path.stat().st_size
            if best_size is None or size < best_size:
                best_path = candidate_path
                best_size = size
                used_dpi = candidate_dpi
            if size <= soft_limit_bytes:
                break

        assert best_path is not None and best_size is not None and used_dpi is not None
        if best_size > hard_limit_bytes:
            raise DiagnosticFigureSizeError(
                f"diagnostic PNG exceeds hard limit: {output} is {best_size} bytes "
                f"after DPI retries (hard limit {hard_limit_bytes} bytes)"
            )
        os.replace(best_path, output)

    soft_exceeded = best_size > soft_limit_bytes
    if soft_exceeded:
        warnings.warn(
            f"diagnostic PNG exceeds soft limit: {output} is {best_size} bytes "
            f"(target {soft_limit_bytes} bytes, hard limit {hard_limit_bytes} bytes)",
            RuntimeWarning,
            stacklevel=2,
        )
    return {
        "path": str(output),
        "bytes": int(best_size),
        "dpi": float(used_dpi),
        "soft_limit_bytes": int(soft_limit_bytes),
        "hard_limit_bytes": int(hard_limit_bytes),
        "soft_limit_exceeded": bool(soft_exceeded),
        "hard_limit_exceeded": False,
    }


def audit_diagnostic_pngs(directory: str | os.PathLike[str], *, recursive: bool = True) -> dict[str, object]:
    """Summarize PNG sizes in a directory for campaign-level QA."""
    root = Path(directory)
    paths = sorted(root.rglob("*.png") if recursive else root.glob("*.png"))
    sizes = [(str(path), int(path.stat().st_size)) for path in paths if path.is_file()]
    size_values = [size for _, size in sizes]
    return {
        "directory": str(root),
        "png_count": len(size_values),
        "total_size_bytes": int(sum(size_values)),
        "max_file_size_bytes": int(max(size_values, default=0)),
        "over_soft_limit_count": int(sum(size > SOFT_LIMIT_BYTES for size in size_values)),
        "over_hard_limit_count": int(sum(size > HARD_LIMIT_BYTES for size in size_values)),
        "files": [{"path": path, "bytes": size} for path, size in sizes],
    }
