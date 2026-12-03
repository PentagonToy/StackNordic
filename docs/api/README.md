# Python API reference

Use StackNordic to inspect stored OpenFOAM results, export fields and prepare datasets for analysis. Start with a case when reading OpenFOAM files or with `Dataset` when you already have exported data.

## Find an API by task

| Task | Reference | Public API |
| --- | --- | --- |
| Inspect stored times and set an OpenFOAM runtime | [Open a case](openfoam.md#case-inspection-and-runtime) | `OpenFOAM.case` |
| Reconstruct fields from processor directories | [Reconstruct a case](openfoam.md#reconstruction) | `case.reconstruct`, `reconstruct` |
| Bring an existing Cartesian HDF5 file into StackNordic | [HDF5 import](dataset.md#hdf5-import) | `Dataset.import_hdf5` |
| Export selected fields as arrays | [Dataset export](dataset.md#dataset-export) | `case.export`, `Dataset.export` |
| Package snapshots or combine them into one HDF5 file | [Dataset storage](dataset.md#snapshot-packaging) | `Dataset.package`, `Dataset.compile` |
| Compute progress variables or reaction rates | [Field computation](fields.md#field-computing) | `Computing`, `case.compute`, `Dataset.compute` |
| Compute gradients, vorticity or other field quantities | [Post-processing](fields.md#post-processing) | `Postprocess`, `case.postprocess`, `Dataset.postprocess` |
| Filter fields and reduce Cartesian resolution | [Filtering and downsampling](filtering.md) | `Filtering`, `Dataset.downsample` |
| Reconstruct a case from the terminal | [Command line](openfoam.md#command-line) | `stacknordic reconstruct` |

[`ExportedDataset`](dataset.md#exporteddataset) and [`ImportedDataset`](dataset.md#hdf5-import) both provide `compute()`, `postprocess()` and `downsample()`. These methods use the result's output directory as the input.

## Explore the API in Python

```python
import stacknordic as sno

dir(sno)
dir(sno.Dataset)
help(sno.OpenFOAM.case)
help(sno.Filtering.flow)
```

## Reference conventions

Signatures mark keyword-only arguments with `*`. Paths accept strings or `pathlib.Path` objects. For OpenFOAM time selection, use `None` for all complete times available to the operation, `(start, end)` for an inclusive range, or `[t1, t2]` for exact stored times.

Use [Case to dataset](../tutorials/case-to-dataset.md) for a complete example and [Stored-data layout](../architecture/data-layout.md) to check geometry and file-format requirements.
