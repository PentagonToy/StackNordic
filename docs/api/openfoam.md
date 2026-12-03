# OpenFOAM cases and reconstruction

Open a stored case to inspect its times and choose the runtime for OpenFOAM commands.

| API | Use it to | Returns |
| --- | --- | --- |
| [`sno.OpenFOAM.case(...)`](#case-inspection-and-runtime) | Inspect a case and select its runtime | Case handle |
| [`case.reconstruct(...)`](#reconstruction) | Reconstruct selected times and fields | `Reconstruction` |
| [`case.export(...)`](dataset.md#dataset-export) | Export stored fields as arrays | `ExportedDataset` |
| [`case.compute(...)`](#casecompute) | Write progress-variable fields into the case | `ComputedFields` |
| [`case.postprocess(...)`](fields.md#openfoam-case) | Apply OpenFOAM function objects | `PostprocessedCase` |

## Case inspection and runtime

`sno.OpenFOAM.case()` inspects stored case data without changing the OpenFOAM case. It recognises reconstructed, `processorN`, and collated `processorsN` layouts.

```python
case = sno.OpenFOAM.case(
    case_dir="cases/TaylorGreenVortex3D",
    of_cmd="openfoam/2512",
    shell="bash",
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `case_dir` | `str \| Path` | Required | OpenFOAM case directory containing `system/controlDict` and `constant/`. |
| `of_cmd` | `str \| None` | `None` | Environment setup command for this case. `None` inherits the active environment. Module shorthands such as `openfoam-org/14` and `openfoam/2512` expand to `module load` commands. |
| `shell` | `str` | `"bash"` | Shell used to evaluate `of_cmd`. |

| Case member | Meaning |
| --- | --- |
| `case_dir` | Resolved source case path |
| `family`, `source_versions` | Detected OpenFOAM family and source versions |
| `reconstructed_times`, `decomposed_times` | Complete physical times in the root case and processor data, respectively |
| `processor_count`, `collated` | Rank count and collated status of the latest complete decomposed time |

Direct export selects the layout separately for each time. The configured runtime is used for OpenFOAM commands. If its family differs from the case family, inspection reports the mismatch and direct reads remain available.

### `case.compute()`

Use `case.compute()` to write derived fields into the existing reconstructed, `processorN`, or collated layout. The generated files are valid OpenFOAM volume fields and are immediately available to `case.export()`.

```python
case.compute(
    *,
    computations,
    times=None,
    n_jobs=None,
    progress=False,
    overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `computations` | `Sequence[ProgressComputation]` | Required | Derived scalar fields to materialise. |
| `times` | `list[float] \| tuple[float, float] \| None` | `None` | Exact physical times, an inclusive range, or every complete time. |
| `n_jobs` | `int \| None` | `None` | Concurrent time/field computations. `-1` uses the available CPU and work limits. |
| `progress` | `bool` | `False` | Show a Hedgehogs progress display. |
| `overwrite` | `bool` | `False` | Replace an existing output field after the replacement is complete. |

```python
# Use a progress declaration from sno.Computing.progress(...)
computed = case.compute(computations=(progress,), progress=True)
print(computed.fields, computed.times)

dataset = case.export(
    output_dir="output/progress",
    fields={"H2": "YH2", "c": "c"},
)
```

Each output is committed atomically beside its source fields. Existing source fields are never rewritten. Explicit scalar boundary values are transformed with the same definition as the internal field, while the source patch structure and boundary types are retained. Computing a field does not rewrite a site-specific decomposition into a different layout.

`ComputedFields` reports `case_dir`, `fields`, `times`, `n_jobs` and `elapsed_seconds`. See [progress-variable declarations](fields.md#snocomputingprogress) and [dataset export](dataset.md#dataset-export).

## Reconstruction

Reconstruct complete physical times from one decomposition. Time zero is included when selected and absent from the destination. Use [direct export](dataset.md#dataset-export) to read stored fields from multiple layouts in the same case.

### `case.reconstruct`

```python
case.reconstruct(
    *,
    output_dir=None,
    times=None,
    fields=None,
    n_jobs=None,
    progress=False,
)
```

This uses the runtime configured by `sno.OpenFOAM.case()`. The function `sno.reconstruct(case_dir=..., ...)` accepts the same options plus `case_dir` and uses the active OpenFOAM environment.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `output_dir` | `str \| Path \| None` | `None` | Reconstructed-time destination. `None` writes completed times into `case_dir`. |
| `times` | `list[float] \| tuple[float, float] \| None` | `None` | Exact physical times, an inclusive `(start, end)` range, or every time present on all processor ranks. |
| `fields` | `Sequence[str] \| None` | `None` | Field names passed to `reconstructPar`; `None` reconstructs all available fields. |
| `n_jobs` | `int \| None` | `None` | Concurrent physical-time reconstructions. `None` uses one worker; `-1` uses up to one worker per available CPU and selected time. |
| `progress` | `bool` | `False` | Show a Hedgehogs progress display. |

```python
from pathlib import Path
import stacknordic as sno

case = sno.OpenFOAM.case(
    case_dir=Path("cases/TaylorGreenVortex3D"),
    of_cmd="openfoam/2512",
    shell="bash",
)

result = case.reconstruct(
    output_dir=Path("output/TaylorGreenVortex3D"),
    times=(0.0, 0.1),
    fields=["U", "p", "nut"],
    n_jobs=4,
    progress=True,
)
```

| `Reconstruction` member | Meaning |
| --- | --- |
| `case_dir`, `output_dir` | Source and destination paths |
| `processor_count`, `fields` | Decomposition size and field selection |
| `reconstructed_times`, `skipped_times` | Times written and selected times already present in the destination |
| `source_family`, `source_versions` | Detected source identity |
| `runtime_family`, `runtime_version` | Detected reconstruction runtime |
| `n_jobs`, `elapsed_seconds` | Worker count and elapsed time |

Each worker runs one `reconstructPar -time ...` process across every processor directory. `n_jobs` controls concurrent times, not the number of OpenFOAM ranks.

Existing root times are preserved. Incomplete processor times are excluded; explicitly requesting one raises an error. Each worker publishes completed times from an isolated case view, then removes the view after success or failure.

For Foundation decompositions read by OpenFOAM.com, the temporary view supplies the missing ESI boundary addressing.

Time selection follows the [API conventions](README.md#reference-conventions), shared with dataset export.

### Command line

Activate the Python environment and OpenFOAM runtime before running the command. The current directory is used as the case by default.

```console
stacknordic reconstruct --n-jobs -1 --progress
```

Select exact times and fields:

```console
stacknordic reconstruct \
    --case-dir cases/TaylorGreenVortex3D \
    --output-dir output/TaylorGreenVortex3D \
    --time 0.05 \
    --time 0.1 \
    --fields U p nut \
    --n-jobs 4 \
    --progress
```

Use `--time-range START END` for an inclusive range. The OpenFOAM-style alias `stacknordic -reconstructPar` accepts the same options. Use `stacknordic reconstruct --help` for option details or `stacknordic --version` for the installed version.
