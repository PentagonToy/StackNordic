# Field computation and post-processing

Declare quantities with `Computing` or `Postprocess`, then evaluate them on an OpenFOAM case or an exported dataset.

| API | Use it to | Returns |
| --- | --- | --- |
| [`sno.Computing.progress(...)`](#snocomputingprogress) | Define a normalised progress variable | `ProgressComputation` |
| [`sno.Computing.reaction_rate(...)`](#snocomputingreaction_rate) | Define a Cantera reaction rate | `ReactionRateComputation` |
| [`sno.Dataset.compute(...)`](#snodatasetcompute) | Store declared quantities in a Cartesian dataset | `ComputedDataset` |
| [`case.compute(...)`](openfoam.md#casecompute) | Store single-species progress variables as OpenFOAM fields | `ComputedFields` |
| [`sno.Postprocess.*(...)`](#operations) | Declare an operation such as a gradient | `PostprocessOperation` |
| [`case.postprocess(...)`](#openfoam-case) | Run OpenFOAM field operations | `PostprocessedCase` |
| [`sno.Dataset.postprocess(...)`](#cartesian-dataset) | Run field operations on a Cartesian dataset | `PostprocessedDataset` |

## Field computing

Use [`Dataset.compute()`](#snodatasetcompute) to store both kinds of quantity in a Cartesian dataset. [`case.compute()`](openfoam.md#casecompute) writes a single-species progress variable into an OpenFOAM case.

### `sno.Computing.progress`

```python
sno.Computing.progress(
    *,
    mechanism,
    equivalence_ratio,
    fuel,
    oxidizer,
    species,
    temperature,
    pressure,
    output="c",
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `mechanism` | `str \| Path` | Required | Cantera mechanism. |
| `equivalence_ratio` | `float` | Required | Positive equivalence ratio used for the reference states. |
| `fuel` | `Mapping[str, float]` | Required | Fuel mole composition. |
| `oxidizer` | `Mapping[str, float]` | Required | Oxidiser mole composition. |
| `species` | `Mapping[str, float]` | Required | Species mass-fraction fields and their linear weights $\alpha_i$. |
| `temperature` | `float` | Required | Unburnt reference temperature in kelvin. |
| `pressure` | `float` | Required | Reference pressure in pascals. |
| `output` | `str` | `"c"` | Stored logical field name. |

The unnormalised progress variable and its normalised form are

$$
Y_c = \sum_i \alpha_i Y_i,
$$

$$
c = \frac{Y_c-Y_{c,u}}{Y_{c,b}-Y_{c,u}}.
$$

The unburnt state is the declared mixture. The burnt state is its constant-enthalpy, constant-pressure Cantera equilibrium state. Negative weights may represent consumed reactants; positive weights may represent products.

```python
import stacknordic as sno

MECHANISM = "h2o2.yaml"

progress = sno.Computing.progress(
    mechanism=MECHANISM,
    equivalence_ratio=0.45,
    fuel={"H2": 1.0},
    oxidizer={"O2": 0.21, "N2": 0.79},
    species={"H2": -1.0, "H2O": 1.0},
    temperature=300.0,
    pressure=101325.0,
    output="c",
)
```

### `sno.Computing.reaction_rate`

```python
sno.Computing.reaction_rate(
    *,
    mechanism,
    species,
    temperature,
    target,
    output,
    pressure=None,
    density=None,
    units="kg/m^3/s",
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `mechanism` | `str \| Path` | Required | Cantera mechanism. |
| `species` | `Mapping[str, str]` | Required | Cantera species names mapped to stored mass-fraction fields. The fields must describe a complete state summing to one. |
| `temperature` | `str` | Required | Stored temperature field in kelvin. |
| `target` | `str \| ProgressComputation` | Required | One Cantera species or a progress-variable definition. |
| `output` | `str` | Required | Stored reaction-rate field name. |
| `pressure` | `str \| None` | `None` | Stored pressure field in pascals. Exactly one of `pressure` and `density` is required. |
| `density` | `str \| None` | `None` | Stored density field in kilograms per cubic metre. Exactly one of `pressure` and `density` is required. |
| `units` | `str` | `"kg/m^3/s"` | Output basis: `"kg/m^3/s"` or `"1/s"`. |

For species $i$, Cantera supplies the molar production rate $\dot{\omega}_i$ and StackNordic computes

$$
\dot{\omega}_{i,m} = W_i\dot{\omega}_i \quad [\mathrm{kg\,m^{-3}\,s^{-1}}].
$$

For the normalised progress variable, the coefficients are inherited from `ProgressComputation`:

$$
\dot{\omega}_{c,m} = \sum_i \frac{\alpha_i}{Y_{c,b}-Y_{c,u}}\dot{\omega}_{i,m}.
$$

Selecting `units="1/s"` returns the corresponding specific source $\dot{\omega}/\rho$. StackNordic records the selected basis in dataset metadata and does not infer it from the output name.

Definitions that share the mechanism, species fields, temperature field and pressure or density field use one Cantera state evaluation per cell chunk.

### Inspect a computation

| Member | Meaning |
| --- | --- |
| `output` | Logical name of the written field |
| `inputs` | Logical fields supplied to the computation |
| `evaluate(field)` | Compute an array in memory. The callable `field(name)` supplies an input array. |
| `manifest()` | Dictionary of inputs, coefficients and physical provenance |
| `state_key()` | On a reaction-rate declaration, identifies the Cantera state shared by compatible computations |

### `sno.Dataset.compute`

Compute the declared fields for every snapshot in an exported Cartesian dataset. Each definition must name the logical scalar fields it reads and a unique output field. Use `dataset.compute(...)` when you have an `ExportedDataset`.

```python
sno.Dataset.compute(
    *, dataset_dir, computations, dtype=None,
    n_jobs=None, progress=False, overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataset_dir` | `str \| Path` | Required | Dataset directory containing `info.json`. |
| `computations` | `Sequence[Computation]` | Required | Progress-variable and reaction-rate declarations. |
| `dtype` | `str \| None` | `None` | Output precision. Use `"float32"` or `"float64"`. The default uses the stored dtype. |
| `n_jobs` | `int \| None` | `None` | The default selects workers automatically for Cantera reaction rates where `fork` is available and uses one worker otherwise. Use `-1` for automatic selection or a positive worker limit. |
| `progress` | `bool` | `False` | Show progress by completed cell range, chunk or whole snapshot, according to the selected execution path. |
| `overwrite` | `bool` | `False` | Allow replacement of existing output fields. |

Workers for ideal-gas Cantera mechanisms take contiguous cell ranges from a queue shared across snapshots. Small snapshots and computations with a nonideal mechanism use whole snapshots as tasks. Worker limits account for available tasks and CPUs. Automatic selection also uses estimated memory, including applicable Slurm CPU and cgroup memory limits. Set `n_jobs=1` to run serially. Use `ComputedDataset.fields` to see the logical fields written. The summary also exposes `dataset_dir`, `snapshots`, `n_jobs` and `elapsed_seconds`.

Resolve field filenames through `info.json`. When replacing fields, StackNordic publishes the new filenames and dtypes together after writing the arrays.

The manifest records the precision of each computed component. Subsequent computation, post-processing, reduction and packaging read each component at its stored precision. Coordinates and fields from the original export retain their original precision.

The example uses `progress` defined above and an argon-free H₂–air dataset with logical fields named `T`, `rho` and the species names below. Both rates use the same Cantera state. If you already hold the result from `case.export()`, call `dataset.compute()` with the same arguments except `dataset_dir`.

```python
state = {name: name for name in ("H2", "H", "O2", "OH", "O", "H2O", "HO2", "H2O2", "N2")}

omega_h2 = sno.Computing.reaction_rate(
    mechanism=MECHANISM,
    species=state,
    temperature="T",
    density="rho",
    target="H2",
    output="omega_H2_mass",
    units="kg/m^3/s",
)

omega_c = sno.Computing.reaction_rate(
    mechanism=MECHANISM,
    species=state,
    temperature="T",
    density="rho",
    target=progress,
    output="omega_c",
    units="1/s",
)

computed = sno.Dataset.compute(
    dataset_dir="datasets/h2",
    computations=(progress, omega_h2, omega_c),
    progress=True,
)
```

## Post-processing

`sno.Postprocess` declares the supported field operations. A declaration records its `kind`, input `field` and `outputs`. Run it with `case.postprocess()` through OpenFOAM or with `sno.Dataset.postprocess()` on a Cartesian dataset.

### Operations

| `sno.Postprocess` factory | Default output | OpenFOAM case | Cartesian dataset | Definition |
| --- | --- | --- | --- | --- |
| `grad(field=..., output=None)` | `grad<field>` | yes | yes | Spatial gradient of a scalar or vector field. |
| `div(field=..., output=None)` | `div<field>` | yes | yes | Divergence of a vector field. |
| `ddt(field=..., output=None)` | `ddt<field>` | runtime-dependent | yes | OpenFOAM temporal derivative or finite difference between stored dataset snapshots. |
| `components(field=..., outputs=None)` | `<field>x`, `<field>y`, `<field>z` | yes | yes | Scalar components of a three-component vector. |
| `mag(field=..., output=None)` | `mag<field>` | yes | yes | Scalar absolute value or vector magnitude. |
| `mag_sqr(field=..., output=None)` | `magSqr<field>` | yes | yes | Squared scalar or vector magnitude. |
| `vorticity(field="U", output="vorticity")` | `vorticity` | yes | yes | Curl of a three-component velocity field. |
| `Q(field="U", output="Q")` | `Q` | yes | yes | Second invariant of the velocity-gradient tensor. |
| `Lambda2(field="U", output="Lambda2")` | `Lambda2` | yes | yes | Intermediate eigenvalue of $S^2 + \Omega^2$. |
| `write_cell_centres(output="C")` | `C` | yes | yes | Cell-centre coordinates. |
| `write_cell_volumes(output="V")` | `V` | yes | yes | Cell volumes. |

All factory arguments are keyword-only. The OpenFOAM implementations of `vorticity`, `Q`, and `Lambda2` currently require the conventional velocity field `U`. Dataset-native implementations accept another three-component field explicitly. `components()` accepts custom output names and requires one name per component.

### OpenFOAM case

```python
case.postprocess(
    *,
    operations,
    times=None,
    n_jobs=None,
    progress=False,
    overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `operations` | `Sequence[PostprocessOperation]` | Required | Operations created by `sno.Postprocess`. |
| `times` | `list[float] \| tuple[float, float] \| None` | `None` | Exact physical times, an inclusive range, or every reconstructed time. |
| `n_jobs` | `int \| None` | `None` | Concurrent time/operation jobs. `-1` uses the available CPU and work limits. |
| `progress` | `bool` | `False` | Show a Hedgehogs progress display. |
| `overwrite` | `bool` | `False` | Replace existing generated fields. |

```python
result = case.postprocess(
    operations=(
        sno.Postprocess.grad(field="U"),
        sno.Postprocess.vorticity(),
        sno.Postprocess.Q(),
    ),
    times=(0.0, 0.1),
    n_jobs=4,
    progress=True,
)
```

`PostprocessedCase` exposes `case_dir`, `fields`, `times`, `n_jobs` and `elapsed_seconds`. This path requires reconstructed time directories. StackNordic looks in `FOAM_APPBIN` and then in `PATH` after applying the case's environment setup. Use the same operation declarations with Foundation 14's `foamPostProcess` and OpenFOAM.com's `postProcess`.

The Foundation utility writes cell volumes as `Vc`. StackNordic publishes that field under the requested name, with `V` as the default.

The offline utilities in Foundation 14 and OpenFOAM.com v2606 reject `ddt` and StackNordic reports their diagnostic. Use `dataset.postprocess()` for a finite difference between exported snapshots.

### Cartesian dataset

```python
sno.Dataset.postprocess(
    *,
    dataset_dir,
    operations,
    n_jobs=None,
    progress=False,
    overwrite=False,
)
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `dataset_dir` | `str \| Path` | Required | Exported Cartesian dataset directory |
| `operations` | `Sequence[PostprocessOperation]` | Required | Operations created by `sno.Postprocess`. |
| `n_jobs` | `int \| None` | `None` | Concurrent snapshot/operation jobs. `-1` uses the available CPU and work limits. |
| `progress` | `bool` | `False` | Show a Hedgehogs progress display. |
| `overwrite` | `bool` | `False` | Replace existing logical fields without overwriting components owned by another field. |

```python
result = dataset.postprocess(
    operations=(
        sno.Postprocess.grad(field="U"),
        sno.Postprocess.mag(field="U"),
        sno.Postprocess.write_cell_volumes(),
    ),
    n_jobs=-1,
    progress=True,
)
```

The example uses `dataset` returned by `case.export()`. Both call forms return `PostprocessedDataset` with `dataset_dir`, `fields`, `snapshots` and `elapsed_seconds`.

Dataset-native post-processing is intentionally limited to single-block Cartesian DNS or LES data with `Nxyz` and one-dimensional cell-centre coordinates. It rejects cell-indexed, moving, curvilinear, unstructured, and topology-changing datasets rather than inferring invalid geometry.
