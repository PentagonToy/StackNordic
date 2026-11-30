"""Persistent derived-field computation for exported datasets."""

from __future__ import annotations

import json
import multiprocessing
import queue
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass, fields, replace
from functools import partial
from itertools import islice
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

from .._progress import finish_progress, start_progress
from ..computing import (
    Computation,
    ProgressComputation,
    ReactionRateComputation,
    _cantera,
    reaction_rate_chunks,
)
from ..resources import memory_bounded_workers, workers
from ._manifest import component_dtype, component_file
from ._output import publish_fields

_CELL_BLOCK = 262_144
_MAX_PROCESS_CELLS = 4 * _CELL_BLOCK


@dataclass(frozen=True, slots=True)
class ComputedDataset:
    """Summary of persisted derived fields."""

    dataset_dir: Path
    fields: tuple[str, ...]
    snapshots: int
    n_jobs: int
    elapsed_seconds: float


def _error(message: str, error_type: type[Exception] = ValueError):
    raise error_type(f"[StackNordic] {message}")


class _Snapshot:
    def __init__(
        self,
        root: Path,
        global_info: dict[str, object],
        record: dict[str, object],
        cell_start: int,
        cell_count: int,
        domain_cells: int,
    ):
        self.root = root
        self.record = record
        self.global_info = global_info
        self.cell_start = cell_start
        self.cell_count = cell_count
        self.domain_cells = domain_cells
        self.fields = {
            name: tuple(components)
            for name, components in global_info["fields"].items()
        }

    def field(self, name: str) -> np.ndarray:
        if name not in self.fields:
            _error(f"computation requested unavailable field {name!r}", KeyError)
        components = self.fields[name]
        if len(components) != 1:
            _error(f"computation input {name!r} must be scalar")
        component = components[0]
        path = self.root / component_file(self.record, component)
        dtype = component_dtype(self.global_info, component, path, self.domain_cells)
        return np.memmap(
            path,
            dtype=dtype,
            mode="r",
            offset=self.cell_start * dtype.itemsize,
            shape=(self.cell_count,),
        )


def _compute_snapshot(
    root: Path,
    stage: Path,
    global_info: dict[str, object],
    record: dict[str, object],
    computations: tuple[Computation, ...],
    dtype: np.dtype,
    progress_callback=None,
    *,
    cell_range: tuple[int, int] | None = None,
) -> tuple[int, dict[str, Path]]:
    domain_cells = int(np.prod(global_info["Nxyz"]))
    cell_start, cell_stop = cell_range or (0, domain_cells)
    cell_count = cell_stop - cell_start
    snapshot = _Snapshot(root, global_info, record, cell_start, cell_count, domain_cells)
    outputs: dict[str, Path] = {}
    snapshot_id = int(record["id"])

    def map_output(path: Path) -> np.memmap:
        return np.memmap(
            path,
            dtype=dtype,
            mode="w+" if cell_range is None else "r+",
            offset=cell_start * dtype.itemsize,
            shape=(cell_count,),
        )

    reaction_groups: dict[tuple[object, ...], list[ReactionRateComputation]] = {}
    for definition in computations:
        if isinstance(definition, ReactionRateComputation):
            reaction_groups.setdefault(definition.state_key(), []).append(definition)
            continue
        path = stage / f"{definition.output}_id{snapshot_id:03d}.dat"
        output = map_output(path)
        progress_fields = {name: snapshot.field(name) for name in definition.inputs}
        for start in range(0, cell_count, _CELL_BLOCK):
            stop = min(start + _CELL_BLOCK, cell_count)
            values = np.full(stop - start, definition.offset)
            for name, coefficient in definition.coefficients.items():
                values += coefficient * np.asarray(
                    progress_fields[name][start:stop], dtype=np.float64
                )
            if not np.all(np.isfinite(values)):
                _error(
                    f"computed field {definition.output!r} contains non-finite values "
                    f"at snapshot {snapshot_id}"
                )
            output[start:stop] = values
            if progress_callback is not None:
                progress_callback(stop - start)
        output.flush()
        del output
        outputs[definition.output] = path
    for reaction_definitions in reaction_groups.values():
        paths = {
            definition.output: stage / f"{definition.output}_id{snapshot_id:03d}.dat"
            for definition in reaction_definitions
        }
        mapped = {name: map_output(path) for name, path in paths.items()}
        try:
            for start, stop, values in reaction_rate_chunks(
                tuple(reaction_definitions), snapshot.field
            ):
                for name, chunk in values.items():
                    if not np.all(np.isfinite(chunk)):
                        _error(
                            f"computed field {name!r} contains non-finite values "
                            f"at snapshot {snapshot_id}"
                        )
                    mapped[name][start:stop] = chunk
                if progress_callback is not None:
                    progress_callback(stop - start)
            for output in mapped.values():
                output.flush()
        finally:
            mapped.clear()
        outputs.update(paths)
    return snapshot_id, outputs


def _worker_definitions(definitions: tuple[Computation, ...]) -> tuple[Computation, ...]:
    # Public definitions contain read-only mapping proxies, which cannot be pickled.
    payload = []
    for definition in definitions:
        mappings = {}
        for item in fields(definition):
            value = getattr(definition, item.name)
            if isinstance(value, Mapping):
                mappings[item.name] = dict(value)
        payload.append(replace(definition, **mappings))

    return tuple(payload)


def _process_task_cells(
    definitions: tuple[Computation, ...],
    domain_cells: int,
    snapshot_count: int,
    requested_workers: int | None,
) -> int:
    max_tasks = snapshot_count * ceil(domain_cells / _CELL_BLOCK)
    cpu_workers = workers(requested_workers, max_tasks)
    if cpu_workers < 2 or domain_cells <= _CELL_BLOCK:
        return domain_cells

    # Nonideal phases can depend on the previous state used by their solver
    mechanisms = {
        definition.mechanism
        for definition in definitions
        if isinstance(definition, ReactionRateComputation)
    }
    ct = _cantera()
    if any(ct.Solution(mechanism).thermo_model != "ideal-gas" for mechanism in mechanisms):
        return domain_cells

    tasks_per_snapshot = ceil(4 * cpu_workers / snapshot_count)
    blocks_per_task = ceil(domain_cells / (_CELL_BLOCK * tasks_per_snapshot))
    return min(domain_cells, _MAX_PROCESS_CELLS, blocks_per_task * _CELL_BLOCK)


def _compute_process_ranges(
    task: Callable[..., tuple[int, dict[str, Path]]],
    records: Sequence[dict[str, object]],
    *,
    domain_cells: int,
    cells_per_task: int,
    worker_count: int,
    progress_callback: Callable[[int], None] | None,
) -> dict[int, dict[str, Path]]:
    split_snapshots = cells_per_task < domain_cells
    spans = (
        (record, start, min(start + cells_per_task, domain_cells))
        for start in range(0, domain_cells, cells_per_task)
        for record in records
    )
    results: dict[int, dict[str, Path]] = {}
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context("fork"),
    ) as executor:
        def submit(record, start, stop):
            span = (start, stop) if split_snapshots else None
            return executor.submit(task, record, cell_range=span), stop - start

        pending = dict(submit(*span) for span in islice(spans, 2 * worker_count))
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                completed_cells = pending.pop(future)
                snapshot_id, outputs = future.result()
                results[snapshot_id] = outputs
                if progress_callback is not None:
                    progress_callback(completed_cells)
                span = next(spans, None)
                if span is not None:
                    next_future, next_cells = submit(*span)
                    pending[next_future] = next_cells

    return results


def compute(
    *,
    dataset_dir: str | Path,
    computations: Sequence[Computation],
    dtype: str | None = None,
    n_jobs: int | None = None,
    progress: bool = False,
    overwrite: bool = False,
) -> ComputedDataset:
    """Persist fields, balancing Cantera work across snapshots and cell ranges."""

    started = perf_counter()
    root = Path(dataset_dir).expanduser().resolve()
    try:
        previous_manifest = (root / "info.json").read_text(encoding="utf-8")
        info = json.loads(previous_manifest)
    except (FileNotFoundError, json.JSONDecodeError):
        _error(f"dataset manifest is unavailable or invalid in {root}")
    global_info = info.get("global", {})
    if global_info.get("layout") != "cartesian" or "Nxyz" not in global_info:
        _error("stored field computation currently requires a verified Cartesian dataset")
    if not isinstance(global_info.get("fields"), dict):
        _error("dataset manifest does not contain logical field mappings")
    records = tuple(info.get("local", ()))
    if not records:
        _error("dataset contains no snapshots")
    definitions = tuple(computations)
    if not definitions:
        _error("computations must contain at least one definition")
    if any(
        not isinstance(item, (ProgressComputation, ReactionRateComputation))
        for item in definitions
    ):
        raise TypeError("computations must contain StackNordic computation contracts")
    names = tuple(item.output for item in definitions)
    if any(not name or name == ".." or Path(name).name != name for name in names):
        _error("computation outputs must be non-empty filenames")
    if len(set(names)) != len(names):
        _error("computation outputs must be unique")
    existing = set(names).intersection(global_info["fields"])
    if existing and not overwrite:
        _error(f"computed fields already exist: {sorted(existing)}", FileExistsError)
    for field, components in global_info["fields"].items():
        for component in components:
            if component != field and component in names:
                _error(f"output component {component!r} is already owned by field {field!r}")
    required = set().union(*(set(item.inputs) for item in definitions))
    unavailable = required.difference(global_info["fields"])
    if unavailable:
        _error(f"computations requested unavailable fields: {sorted(unavailable)}", KeyError)
    output_dtype = np.dtype(global_info["dtype"] if dtype is None else dtype)
    if output_dtype.name not in {"float32", "float64"}:
        _error("dtype must be 'float32', 'float64', or None")
    algebraic_count = sum(
        isinstance(definition, ProgressComputation) for definition in definitions
    )
    reaction_count = len(
        {
            definition.state_key()
            for definition in definitions
            if isinstance(definition, ReactionRateComputation)
        }
    )
    work_per_cell = algebraic_count + reaction_count
    domain_cells = int(np.prod(global_info["Nxyz"]))
    if domain_cells < 1:
        _error("dataset grid must contain at least one cell")
    process_parallel = reaction_count > 0 and "fork" in multiprocessing.get_all_start_methods()
    requested_workers = -1 if n_jobs is None and process_parallel else n_jobs
    process_cells = (
        _process_task_cells(definitions, domain_cells, len(records), requested_workers)
        if process_parallel
        else domain_cells
    )
    task_count = ceil(domain_cells / process_cells) * len(records)
    estimated_worker_bytes = 512 * 1024**2
    if reaction_count and requested_workers == -1:
        # Memory-mapped pages can stay resident while a worker owns the range
        input_dtypes = global_info.get("component_dtypes", {})
        previous_computations = (global_info.get("metadata") or {}).get("computing", {})
        input_bytes_per_cell = sum(
            np.dtype(
                input_dtypes.get(component)
                or ("float64" if component in previous_computations else global_info["dtype"])
            ).itemsize
            for field in required
            for component in global_info["fields"][field]
        )
        output_bytes_per_cell = len(names) * output_dtype.itemsize
        estimated_worker_bytes += process_cells * (
            input_bytes_per_cell + output_bytes_per_cell
        )
    selected_workers = memory_bounded_workers(
        requested_workers, task_count, estimated_worker_bytes
    )

    stage = Path(tempfile.mkdtemp(prefix=".stacknordic-compute-", dir=root))
    reporter = (
        start_progress(domain_cells * len(records) * work_per_cell, "StackNordic computing")
        if progress
        else None
    )
    results: dict[int, dict[str, Path]] = {}
    try:
        updates: queue.SimpleQueue[int] = queue.SimpleQueue()

        def task(index: int, callback=None):
            return _compute_snapshot(
                root,
                stage,
                global_info,
                records[index],
                definitions,
                output_dtype,
                callback,
            )

        def report_updates() -> None:
            if reporter is None:
                return
            completed = 0
            while True:
                try:
                    completed += updates.get_nowait()
                except queue.Empty:
                    break
            if completed:
                reporter.update(completed)

        if selected_workers == 1:
            callback = reporter.update if reporter is not None else None
            completed = (task(index, callback) for index in range(len(records)))
            for snapshot_id, outputs in completed:
                results[snapshot_id] = outputs
        elif process_parallel:
            if process_cells < domain_cells:
                for record in records:
                    snapshot_id = int(record["id"])
                    for name in names:
                        path = stage / f"{name}_id{snapshot_id:03d}.dat"
                        with path.open("xb") as stream:
                            stream.truncate(domain_cells * output_dtype.itemsize)

            process_task = partial(
                _compute_snapshot,
                root,
                stage,
                global_info,
                computations=_worker_definitions(definitions),
                dtype=output_dtype,
            )
            results = _compute_process_ranges(
                process_task,
                records,
                domain_cells=domain_cells,
                cells_per_task=process_cells,
                worker_count=selected_workers,
                progress_callback=(
                    (lambda cells: reporter.update(cells * work_per_cell))
                    if reporter is not None
                    else None
                ),
            )
        else:
            with ThreadPoolExecutor(max_workers=selected_workers) as executor:
                callback = updates.put if reporter is not None else None
                pending = {
                    executor.submit(task, index, callback)
                    for index in range(len(records))
                }
                while pending:
                    done, pending = wait(
                        pending,
                        timeout=0.1,
                        return_when=FIRST_COMPLETED,
                    )
                    report_updates()
                    for future in done:
                        snapshot_id, outputs = future.result()
                        results[snapshot_id] = outputs
                report_updates()
        metadata = global_info.setdefault("metadata", {})
        computation_metadata = metadata.setdefault("computing", {})
        for definition in definitions:
            computation_metadata[definition.output] = definition.manifest()
        publish_fields(
            root,
            stage,
            previous_manifest,
            info,
            fields=(
                (record, name, path)
                for record in records
                for name, path in results[int(record["id"])].items()
            ),
            mappings={name: (name,) for name in names},
            dtype=output_dtype.str,
        )
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        if reporter is not None:
            finish_progress(reporter)
    shutil.rmtree(stage, ignore_errors=True)
    return ComputedDataset(
        dataset_dir=root,
        fields=names,
        snapshots=len(records),
        n_jobs=selected_workers,
        elapsed_seconds=perf_counter() - started,
    )
