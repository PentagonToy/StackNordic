# Dataset export and storage

Export OpenFOAM fields or import Cartesian HDF5 snapshots to create a StackNordic dataset. Package selected fields as HDF5 snapshots or combine them into a single time series.

| API | Use it to | Returns |
| --- | --- | --- |
| [`case.export(...)` or `sno.Dataset.export(...)`](#dataset-export) | Read OpenFOAM fields into arrays and a manifest | `ExportedDataset` |
| [`sno.Dataset.import_hdf5(...)`](#hdf5-import) | Import Cartesian HDF5 snapshots with explicit field and grid mappings | `ImportedDataset` |
| [`sno.Dataset.package(...)`](#snapshot-packaging) | Write one HDF5 file per Cartesian snapshot | `PackagedDataset` |
| [`sno.Dataset.compile(...)`](#snodatasetcompile) | Combine compatible packages into one HDF5 time series | `CompiledDataset` |

## Dataset export

`case.export()` converts selected OpenFOAM volume fields into NumPy-compatible scalar arrays and an `info.json` manifest. Use `case.export()` to apply the runtime configured by [`OpenFOAM.case()`](openfoam.md#case-inspection-and-runtime). Use `sno.Dataset.export(case_dir=..., ...)` to export directly from a path with the active OpenFOAM environment.

```python
case.export(
    *,
    output_dir,
    fields,
    times=None,
    dtype="float32",
    mode="direct",
    metadata=None,
    n_jobs=None,
    progress=False,
    overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `output_dir` | `str \| Path` | Required | Dataset destination. A missing or empty directory is accepted. |
| `fields` | `Mapping[str, str \| Sequence[str]]` | Required | OpenFOAM field names mapped to exported scalar component names. |
| `times` | `list[float] \| tuple[float, float] \| None` | `None` | Exact times, an inclusive range, or every complete time. |
| `dtype` | `"float32" \| "float64"` | `"float32"` | Stored floating-point type. |
| `mode` | `"direct" \| "reconstruct"` | `"direct"` | Read existing reconstructed or decomposed data directly, or reconstruct selected results in an isolated workspace. |
| `metadata` | `Mapping[str, object] \| None` | `None` | JSON-compatible user metadata. |
| `n_jobs` | `int \| None` | `None` | Concurrent export workers. `-1` uses the time-field work count, allocated CPUs and available-memory limit. |
| `progress` | `bool` | `False` | Show completed time-field tasks with a Hedgehogs progress display. |
| `overwrite` | `bool` | `False` | Replace a non-empty existing dataset only after the new export completes. |

`times=None` selects every complete time. A tuple such as `(0.00114, 0.00120)` selects the inclusive range. A list such as `[0.00114, 0.00120]` selects exactly those two values; a two-element list is not interpreted as a range.

`mode="direct"` prefers a complete reconstructed time and otherwise reads `processorN`, `processorsN` or `processorsN_a-b` data without creating reconstructed time directories. Decomposition and `cellProcAddressing` are resolved for every time, so a changing rank layout or time-local mesh is not treated as static.

A grouped-collated snapshot is complete when its files cover all declared ranks. Use a destination outside the input case or a dedicated subdirectory. Export and packaging reject a destination that would replace their input or one of its parent directories.

When the first field of a reconstructed snapshot is uniform, StackNordic reads the mesh owner and neighbour lists to determine the cell count.

For decomposed data, mesh addressing is indexed once per mesh generation and shared read-only through a memory map. Independent time-field tasks run in worker processes and write directly to staged arrays. Automatic worker selection respects the active Slurm or container memory limit before using the allocated CPUs.

If `rho` is requested but not stored, direct mode derives it from `p`, `T`, complete species mass fractions and molecular weights when the case declares a multicomponent `perfectGas` equation of state. Stored density remains authoritative, and unsupported thermodynamic contracts fail explicitly.

Each scalar requires one output name, a vector three names, a symmetric tensor six names and a tensor nine names. In `mode="reconstruct"`, StackNordic can generate `gradU` and `gradp` with the [active runtime's post-processing utility](fields.md#openfoam-case). Direct mode reports the required action when a requested field is missing.

```python
from pathlib import Path
import stacknordic as sno

case = sno.OpenFOAM.case(
    case_dir=Path("cases/Premixed_H2"),
    of_cmd="openfoam/2512",
    shell="bash",
)

dataset = case.export(
    output_dir=Path("dataset/rawdata/output/phi045"),
    fields={
        "U": ("UX_ms-1", "UY_ms-1", "UZ_ms-1"),
        "p": "P_Pa",
        "T": "T_K",
    },
    times=[0.00114, 0.00120],
    n_jobs=-1,
    progress=True,
)
```

For a verified single-block Cartesian mesh, StackNordic records `Nxyz` and one-dimensional cell-centre coordinates. General, moving and topology-changing meshes remain cell-indexed; no fixed Cartesian geometry is invented. Export is staged beside `output_dir`, committed atomically and removed completely after failure.

### `ExportedDataset`

The summary exposes `case_dir`, `output_dir`, `fields`, `times`, `dtype`, `mode`, `snapshots` and `elapsed_seconds`. The output directory contains the arrays and `info.json`.

| Method | Equivalent path-based call |
| --- | --- |
| `dataset.compute(...)` | [`sno.Dataset.compute(dataset_dir=dataset.output_dir, ...)`](fields.md#snodatasetcompute) |
| `dataset.postprocess(...)` | [`sno.Dataset.postprocess(dataset_dir=dataset.output_dir, ...)`](fields.md#cartesian-dataset) |
| `dataset.downsample(...)` | [`sno.Dataset.downsample(dataset_dir=dataset.output_dir, ...)`](filtering.md#datasetdownsample) |

## HDF5 import

Use `sno.Dataset.import_hdf5()` to prepare an existing Cartesian HDF5 archive for StackNordic. Map each logical field and coordinate axis to its HDF5 dataset path.

```python
sno.Dataset.import_hdf5(
    *, source, output_dir, fields, grid, time=None,
    dtype="float32", metadata=None, overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `source` | path or `Mapping[float, path]` | Required | One HDF5 snapshot file, or physical times in seconds mapped to snapshot files |
| `output_dir` | path | Required | Destination for the native StackNordic dataset |
| `fields` | `Mapping[str, str]` | Required | StackNordic logical field names mapped to source dataset paths |
| `grid` | `Mapping[str, str]` | Required | Keys `x`, `y` and `z` mapped to 1D cell-centre coordinate datasets in metres |
| `time` | `float \| None` | `None` | Physical time in seconds. Required when passing a single path. |
| `dtype` | `"float32" \| "float64"` | `"float32"` | Precision of the written fields and coordinates |
| `metadata` | `Mapping[str, object] \| None` | `None` | Additional JSON-compatible metadata |
| `overwrite` | `bool` | `False` | Replace a non-empty output directory after a successful import |

Arrays use `(z, y, x)` order. A trailing axis may hold one, three, six or nine components and is written in source order. Three-component fields use the suffixes `_x`, `_y` and `_z`. Tensor components are numbered from zero. Coordinates must be finite and strictly increasing, and every snapshot must share the same grid and field shapes.

```python
import stacknordic as sno

dataset = sno.Dataset.import_hdf5(
    source="archive/eth_snapshot.h5",
    output_dir="output/eth",
    fields={"T": "T_K", "rho": "RHO", "U": "U", "H2O": "species_fields/H2O"},
    grid={"x": "grid/x_axis", "y": "grid/y_axis", "z": "grid/z_axis"},
    time=0.0,  # Physical time from the archive metadata
)
```

For multiple files, pass `source={0.0: "archive/eth_0.h5", 0.001: "archive/eth_1.h5"}` and omit `time`. Use the actual physical times from the archive. StackNordic sorts the snapshots by time, copies the selected fields in slabs, records the source mappings in `info.json`, and publishes the completed dataset atomically. The import needs disk space for the staged arrays.

`ImportedDataset` exposes `sources`, `output_dir`, `fields`, `times`, `dtype`, `snapshots` and `elapsed_seconds`. Use the same [dataset methods](#exporteddataset) to compute fields, post-process or downsample the imported data.

## Snapshot packaging

`sno.Dataset.package()` writes each Cartesian snapshot as one portable HDF5 file. Source arrays remain memory-mapped and are copied in bounded slabs.

```python
sno.Dataset.package(
    *,
    dataset_dir,
    output_dir,
    name,
    format="hdf5",
    fields,
    compression="lzf",
    n_jobs=None,
    progress=False,
    overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataset_dir` | `str \| Path` | Required | Cartesian StackNordic dataset. |
| `output_dir` | `str \| Path` | Required | Destination for packaged snapshots. |
| `name` | `str` | Required | Filename stem; snapshot identifiers are appended automatically. |
| `format` | `str` | `"hdf5"` | Package format. Only `"hdf5"` is currently supported. |
| `fields` | `Mapping[str, str]` | Required | Logical source fields mapped to relative HDF5 paths. |
| `compression` | `None \| "lzf" \| "gzip"` | `"lzf"` | HDF5 dataset compression. |
| `n_jobs` | `int \| None` | `None` | Concurrent snapshots. `-1` is bounded by snapshots, CPUs and estimated memory. |
| `progress` | `bool` | `False` | Show a Hedgehogs progress display. |
| `overwrite` | `bool` | `False` | Replace an existing package only after the new package completes. |

Each `/`-separated output segment is stripped of surrounding whitespace. `"species_fields/H2O2"` and `"species_fields / H2O2"` therefore select the same dataset path. Empty segments, parent traversal and dataset/group collisions are rejected.

The example uses `dataset` from an export whose mesh has a verified Cartesian grid.

```python
packaged = sno.Dataset.package(
    dataset_dir=dataset.output_dir,
    output_dir="output/packed",
    name="phi045",
    fields={"U": "fields/U", "p": "fields/p", "T": "fields/T"},
    progress=True,
)
```

Scalars use `(z, y, x)` order; multi-component fields add a final component axis, giving `(z, y, x, 3)` for velocity. Grid axes use `grid/x_axis`, `grid/y_axis` and `grid/z_axis`.

HDF5 attributes retain physical time, stored precision and dataset metadata. Each packaging call uses one dtype for the grid and selected fields across all snapshots. If any selected component or grid coordinate uses `float64`, the package uses `float64`. The embedded contract records logical field paths, component order, grid paths, shape and dtype.

`PackagedDataset` exposes the generated `files`, paths `dataset_dir` and `output_dir`, `format`, `snapshots`, `n_jobs` and `elapsed_seconds`. Packaging writes to a staging directory and publishes the completed output atomically.

### `sno.Dataset.compile`

`sno.Dataset.compile()` combines compatible snapshot packages into one self-describing HDF5 time series. It validates the embedded contracts before writing and does not infer fields from arbitrary HDF5 layouts.

```python
sno.Dataset.compile(
    *,
    dataset_dir,
    output_file,
    pattern,
    progress=False,
    overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataset_dir` | `str \| Path` | Required | Directory containing StackNordic snapshot packages. |
| `output_file` | `str \| Path` | Required | Compiled HDF5 destination. |
| `pattern` | `str` | Required | Glob selecting snapshot packages, for example `"*phi045_id*.h5"`. |
| `progress` | `bool` | `False` | Show a Hedgehogs progress display. |
| `overwrite` | `bool` | `False` | Replace an existing file only after the new series completes. |

```python
compiled = sno.Dataset.compile(
    dataset_dir=packaged.output_dir,
    output_file="output/phi045.h5",
    pattern="*phi045_id*.h5",
    progress=True,
)
```

The compiled file stores the Cartesian grid once and places each snapshot under an `id_NNN` group. Snapshot identifiers and physical times remain available in the series metadata. Publication is atomic and incomplete temporary files are removed. `CompiledDataset` exposes `output_file`, `source_files`, `dataset_dir`, `snapshots` and `elapsed_seconds`.
