"""Import mapped Cartesian HDF5 snapshots into StackNordic's native layout."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from ._output import preserve_source, publish_directory
from ._result import DatasetOperations

_COMPONENT_SUFFIXES = {
    1: ("",),
    3: ("_x", "_y", "_z"),
    6: tuple(f"_{index}" for index in range(6)),
    9: tuple(f"_{index}" for index in range(9)),
}
_READ_BYTES = 64 * 1024**2


@dataclass(frozen=True, slots=True)
class ImportedDataset(DatasetOperations):
    """Paths, fields, and physical times in an imported Cartesian dataset."""

    sources: tuple[Path, ...]
    output_dir: Path
    fields: tuple[str, ...]
    times: tuple[float, ...]
    dtype: str
    snapshots: int
    elapsed_seconds: float


def _snapshots(
    source: str | Path | Mapping[float, str | Path], time: float | None
) -> tuple[tuple[float, Path], ...]:
    if isinstance(source, Mapping):
        if time is not None:
            raise ValueError("[StackNordic] omit time when source maps physical times to files")
        entries = source.items()
    else:
        entries = ((time, source),)
    snapshots: dict[float, Path] = {}
    for value, path in entries:
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("[StackNordic] each HDF5 snapshot requires a finite physical time")
        physical_time = float(value)
        if physical_time in snapshots:
            raise ValueError(f"[StackNordic] duplicate HDF5 snapshot time: {physical_time:g}")
        snapshots[physical_time] = Path(path).expanduser().resolve()
    if not snapshots:
        raise ValueError("[StackNordic] provide at least one HDF5 snapshot")

    return tuple(sorted(snapshots.items()))


def _dataset(file: h5py.File, path: str) -> h5py.Dataset:
    dataset = file.get(path)
    if dataset is None:
        raise ValueError(f"[StackNordic] missing HDF5 dataset {path!r} in {file.filename}")
    if not isinstance(dataset, h5py.Dataset):
        raise TypeError(f"[StackNordic] HDF5 path {path!r} must point to a dataset")
    if dataset.dtype.kind not in "iuf":
        raise ValueError(f"[StackNordic] HDF5 dataset {path!r} must contain real numbers")
    return dataset


def _grid(file: h5py.File, paths: Mapping[str, str], dtype: np.dtype) -> dict[str, np.ndarray]:
    axes = {}
    for axis in "xyz":
        dataset = _dataset(file, paths[axis])
        if dataset.ndim != 1 or dataset.size == 0:
            raise ValueError(f"[StackNordic] HDF5 grid axis {axis!r} must be a non-empty 1D array")
        values = dataset[:]
        stored = values.astype(dtype)
        if not np.isfinite(stored).all() or np.any(stored[1:] <= stored[:-1]):
            raise ValueError(
                f"[StackNordic] HDF5 grid axis {axis!r} must be finite and strictly increasing "
                f"at {dtype} precision"
            )
        axes[axis] = values
    return axes


def _write_field(dataset: h5py.Dataset, files: tuple[Path, ...], dtype: np.dtype) -> None:
    plane_bytes = math.prod(dataset.shape[1:]) * max(dataset.dtype.itemsize, dtype.itemsize)
    depth = max(1, _READ_BYTES // plane_bytes)
    if dataset.chunks is not None and dataset.chunks[0] <= depth:
        depth -= depth % dataset.chunks[0]
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("wb")) for path in files]
        for start in range(0, dataset.shape[0], depth):
            slab = dataset[start : start + depth]
            if slab.ndim == 3:
                slab = slab[..., None]
            for index, stream in enumerate(streams):
                np.ascontiguousarray(slab[..., index], dtype=dtype).tofile(stream)


def import_hdf5(
    *,
    source: str | Path | Mapping[float, str | Path],
    output_dir: str | Path,
    fields: Mapping[str, str],
    grid: Mapping[str, str],
    time: float | None = None,
    dtype: str = "float32",
    metadata: Mapping[str, object] | None = None,
    overwrite: bool = False,
) -> ImportedDataset:
    """Import Cartesian HDF5 fields in (z, y, x[, component]) order.

    Map logical field names and grid axes to HDF5 dataset paths. Pass a file
    with its physical time in seconds, or map physical times to files that
    share the same grid. Fields are copied in slabs into an isolated native
    dataset, which can be passed directly to compute, downsample or postprocess.
    """

    started = perf_counter()
    snapshots = _snapshots(source, time)
    destination = Path(output_dir).expanduser().resolve()
    for _, path in snapshots:
        preserve_source(path, destination)
    if dtype not in {"float32", "float64"}:
        raise ValueError("[StackNordic] dtype must be 'float32' or 'float64'")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("[StackNordic] fields must map logical names to HDF5 dataset paths")
    if not isinstance(grid, Mapping) or grid.keys() != {"x", "y", "z"}:
        raise ValueError("[StackNordic] grid must map x, y and z to HDF5 dataset paths")
    for name in fields:
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in {".", ".."}
            or any(character in name for character in ("/", "\\", "\0"))
        ):
            raise ValueError("[StackNordic] logical fields must be non-empty filenames")
    paths = (*fields.values(), *grid.values())
    if any(not isinstance(path, str) or not path.strip() for path in paths):
        raise ValueError("[StackNordic] HDF5 dataset paths must be non-empty strings")
    if destination.exists() and (
        not destination.is_dir() or (any(destination.iterdir()) and not overwrite)
    ):
        raise FileExistsError(f"[StackNordic] cannot replace output: {destination}")

    storage_dtype = np.dtype(dtype)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".stacknordic-import-", dir=destination.parent))
    try:
        (stage / "data").mkdir()
        (stage / "grid").mkdir()
        grid_files = {axis: f"./grid/{axis.upper()}_m.dat" for axis in "xyz"}
        reference_grid: dict[str, np.ndarray] = {}
        field_groups: dict[str, tuple[str, ...]] = {}
        records = []
        for index, (physical_time, path) in enumerate(snapshots):
            with h5py.File(path, "r") as file:
                axes = _grid(file, grid, storage_dtype)
                if index == 0:
                    reference_grid = axes
                    for axis, values in axes.items():
                        values.astype(storage_dtype).tofile(stage / grid_files[axis])
                elif any(not np.array_equal(axes[axis], reference_grid[axis]) for axis in "xyz"):
                    raise ValueError(f"[StackNordic] HDF5 snapshot grid differs: {path}")

                shape = tuple(len(axes[axis]) for axis in "zyx")
                record = {"id": index, "time [s]": physical_time, "cells": math.prod(shape)}
                used_components: set[str] = set()
                for name, dataset_path in fields.items():
                    dataset = _dataset(file, dataset_path)
                    count = dataset.shape[-1] if dataset.ndim == 4 else 1
                    if (
                        dataset.ndim not in {3, 4}
                        or dataset.shape[:3] != shape
                        or count not in _COMPONENT_SUFFIXES
                    ):
                        raise ValueError(
                            f"[StackNordic] HDF5 field {dataset_path!r} has shape {dataset.shape}; "
                            f"expected {shape} or a trailing axis with 1, 3, 6 or 9 components"
                        )
                    components = tuple(name + suffix for suffix in _COMPONENT_SUFFIXES[count])
                    if used_components.intersection(components):
                        raise ValueError(
                            f"[StackNordic] component names collide for field {name!r}"
                        )
                    used_components.update(components)
                    if index == 0:
                        field_groups[name] = components
                    elif components != field_groups[name]:
                        raise ValueError(
                            f"[StackNordic] component count changed for field {name!r}"
                        )
                    filenames = tuple(f"./data/{item}_id{index:03d}.dat" for item in components)
                    _write_field(
                        dataset, tuple(stage / filename for filename in filenames), storage_dtype
                    )
                    record.update(
                        {
                            f"{item} filename": filename
                            for item, filename in zip(components, filenames, strict=True)
                        }
                    )
                records.append(record)

        info = {
            "global": {
                "snapshots": len(snapshots),
                "variables": [item for group in field_groups.values() for item in group],
                "dtype": dtype,
                "layout": "cartesian",
                "grid": grid_files,
                "fields": field_groups,
                "Nxyz": [len(reference_grid[axis]) for axis in "xyz"],
                "metadata": {
                    **dict(metadata or {}),
                    "hdf5_import": {
                        "sources": [str(path) for _, path in snapshots],
                        "fields": dict(fields),
                        "grid": dict(grid),
                    },
                },
            },
            "local": records,
        }
        (stage / "info.json").write_text(
            json.dumps(info, indent=4, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        publish_directory(stage, destination, overwrite=overwrite)
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    return ImportedDataset(
        sources=tuple(path for _, path in snapshots),
        output_dir=destination,
        fields=tuple(fields),
        times=tuple(value for value, _ in snapshots),
        dtype=dtype,
        snapshots=len(snapshots),
        elapsed_seconds=perf_counter() - started,
    )
