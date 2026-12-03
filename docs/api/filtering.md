# Filtering and downsampling

Choose how to reduce each logical field, then apply a box or Gaussian kernel on a Cartesian grid.

| API | Use it to | Returns |
| --- | --- | --- |
| [`sno.Filtering(...)`](#snofiltering) | Supply a custom reduction contract | `Filtering` |
| [`sno.Filtering.flow(...)`](#flow) | Configure an incompressible or compressible flow | `Filtering` |
| [`sno.Filtering.combustion(...)`](#combustion) | Configure a premixed or non-premixed flame | `Filtering` |
| [`sno.Dataset.downsample(...)`](#datasetdownsample) | Write a coarser native dataset or HDF5 time series | `DownsampledDataset` |

## `sno.Filtering`

```python
sno.Filtering(
    density=None,
    mean=(),
    favre=(),
    variance={},
    stress={},
    energy={},
    specific={},
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `density` | `str \| None` | `None` | Density field used by Favre reductions. |
| `mean` | `Sequence[str]` | `()` | Fields reduced by an unweighted spatial mean. |
| `favre` | `Sequence[str]` | `()` | Fields reduced as $\widetilde{\phi}=\overline{\rho\phi}/\overline{\rho}$. |
| `variance` | `Mapping[str, str]` | `{}` | Scalar source fields mapped to variance outputs. Both moments use density weighting when `density` is supplied. |
| `stress` | `Mapping[str, str]` | `{}` | Three-component velocity fields mapped to six-component SGS stress outputs. Both moments use density weighting when `density` is supplied. |
| `energy` | `Mapping[str, str]` | `{}` | SGS stress outputs mapped to SGS kinetic-energy outputs. |
| `specific` | `Mapping[str, str]` | `{}` | Filtered volumetric sources mapped to specific-source outputs obtained by division by filtered density. |

A field can appear in `mean` and also supply a variance or stress. With density, the output in `mean` is the Reynolds mean and the central moment uses its own Favre mean. Without density, both terms of each central moment use unweighted spatial means.

### Flow

```python
sno.Filtering.flow(
    *, regime, velocity="U", pressure="p", density=None,
    sgs_stress=None, sgs_energy=None,
)
```

Choose `regime="incompressible"` for ordinary spatial means. Use `"compressible"` with a density field to Favre-filter velocity. Provide output names for the optional stress and energy terms.

```python
filtering = sno.Filtering.flow(
    regime="compressible",
    density="rho",
    velocity="U",
    pressure="p",
    sgs_stress="tau_sgs",
    sgs_energy="k_sgs",
)
```

### Combustion

```python
sno.Filtering.combustion(
    *, regime, flow, density=None, velocity="U", pressure="p", temperature="T",
    progress=None, progress_variance=None, mixture_fraction=None,
    mixture_fraction_variance=None, species=(), reaction_rate=None,
    specific_reaction_rate=None, sgs_stress=None, sgs_energy=None,
)
```

Set `progress` for `regime="premixed"` or `mixture_fraction` for `regime="non-premixed"`. Their optional variance arguments name the corresponding output. `species` names transported mass fractions. `flow="compressible"` requires `density` and uses Favre means for transported fields. `flow="incompressible"` uses ordinary means.

```python
filtering = sno.Filtering.combustion(
    regime="premixed",
    flow="compressible",
    density="rho",
    velocity="U",
    pressure="p",
    temperature="T",
    progress="c",
    progress_variance="c_var",
    species=("H2", "H", "O2", "OH", "O", "H2O", "HO2", "H2O2", "N2"),
    reaction_rate="omega_c_mass",
    specific_reaction_rate="omega_c",
)
```

Supply `reaction_rate` to filter a volumetric source. `specific_reaction_rate` requires that source and a density field. When `specific_reaction_rate` is provided, StackNordic derives the specific source after filtering:

$$
\dot{\omega}_c = \frac{\overline{\dot{\omega}_{c,m}}}{\overline{\rho}}.
$$

## `Dataset.downsample`

```python
sno.Dataset.downsample(
    *,
    dataset_dir,
    factor,
    filtering,
    output_dir=None,
    output_file=None,
    fields=None,
    kernel="box",
    sigma=None,
    boundary="reflect",
    dtype="float32",
    compression="lzf",
    n_jobs=None,
    progress=False,
    overwrite=False,
)
```

Use `dataset.downsample(...)` to reduce a dataset returned by `case.export()`. Use the path-based call for a dataset already on disk, a directory of HDF5 packages or a compiled HDF5 series.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataset_dir` | `str \| Path` | Required for class call | Native dataset directory, snapshot-package directory or compiled HDF5 series. |
| `factor` | `tuple[int, int, int]` | Required | Output stride in public `(x, y, z)` order. |
| `filtering` | `sno.Filtering` | Required | Physical field-reduction contract. |
| `output_dir` | `str \| Path \| None` | `None` | Native StackNordic dataset destination. Mutually exclusive with `output_file`. |
| `output_file` | `str \| Path \| None` | `None` | Self-describing compiled HDF5 destination. Mutually exclusive with `output_dir`. |
| `fields` | `Mapping[str, str] \| None` | `None` | Logical output fields mapped to HDF5 paths. Required with `output_file`. |
| `kernel` | `"box" \| "gaussian"` | `"box"` | Spatial filtering kernel. |
| `sigma` | `tuple[float, float, float] \| None` | `None` | Gaussian standard deviation in source-cell units and public `(x, y, z)` order. Required for `kernel="gaussian"`. |
| `boundary` | `"reflect" \| "nearest" \| "wrap"` | `"reflect"` | Gaussian boundary extension. |
| `dtype` | `"float32" \| "float64"` | `"float32"` | Stored output precision. |
| `compression` | `None \| "lzf" \| "gzip"` | `"lzf"` | HDF5 compression used with `output_file`. |
| `n_jobs` | `int \| None` | `None` | Concurrent snapshots. `-1` is bounded by work, CPUs and estimated memory. |
| `progress` | `bool` | `False` | Show a Hedgehogs progress display. |
| `overwrite` | `bool` | `False` | Replace an existing output only after the new dataset completes. |

```python
les = dataset.downsample(
    output_dir="output/les",
    factor=(8, 8, 8),
    filtering=filtering,
    n_jobs=-1,
    progress=True,
)
```

Box filtering uses each non-overlapping block and trims only incomplete cells at the upper end of an axis. Gaussian filtering smooths the source field and samples at output-cell centres. The output manifest records the kernel, factor, Gaussian parameters and source dataset.

Passing `output_file` filters snapshots in parallel and commits each completed snapshot to one HDF5 series through a single writer. Temporary snapshots are bounded by the worker count, deleted after commit and removed after failure or interruption.

Choose a destination that preserves the input dataset and its parent directories.

```python
les = sno.Dataset.downsample(
    dataset_dir="output/phi045.h5",
    output_file="output/les/phi045.h5",
    factor=(8, 8, 8),
    filtering=filtering,
    fields={
        "c": "fields/c",
        "c_var": "fields/c_var",
        "T": "fields/T",
        "rho": "fields/rho",
        "U": "fields/U",
        "H2": "species/H2",
    },
    n_jobs=-1,
    progress=True,
)
```

`DownsampledDataset` reports `input_dir`, `output_dir`, `output_file`, `kernel`, `factor`, `snapshots`, `n_jobs` and `elapsed_seconds`. `output_file` is set for a compiled HDF5 destination.
