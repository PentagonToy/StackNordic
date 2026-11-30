"""Dataset manifest compatibility helpers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np


def component_file(record: Mapping[str, object], component: str) -> str:
    """Return a component path from current or legacy export manifests."""

    key = f"{component} filename"
    if key in record:
        return str(record[key])
    if component in record:
        return str(record[component])
    raise KeyError(key)


def component_dtype(
    info: Mapping[str, object], component: str, path: Path, cell_count: int
) -> np.dtype:
    """Resolve stored precision, including derived files written by older releases."""

    default_dtype = np.dtype(info["dtype"])
    declared_dtype = info.get("component_dtypes", {}).get(component)
    if declared_dtype is not None:
        return np.dtype(declared_dtype)
    metadata = info.get("metadata") or {}
    if component not in metadata.get("computing", {}):
        return default_dtype

    # Older compute manifests identified the output but omitted its precision
    file_bytes = path.stat().st_size
    if file_bytes == cell_count * default_dtype.itemsize:
        return default_dtype
    for dtype in (np.dtype("float32"), np.dtype("float64")):
        if file_bytes == cell_count * dtype.itemsize:
            return dtype
    raise ValueError(
        f"[StackNordic] computed component {component!r} has an invalid file size: {path}"
    )
