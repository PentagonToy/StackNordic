from __future__ import annotations

import importlib
import json
import multiprocessing
from dataclasses import replace
from pathlib import Path

import cantera as ct
import h5py
import numpy as np
import pytest

import stacknordic as sno
from stacknordic import resources


def _dataset(tmp_path: Path, fields: dict[str, np.ndarray], *, dtype="float32") -> Path:
    root = tmp_path / "dataset"
    data = root / "data"
    grid = root / "grid"
    data.mkdir(parents=True)
    grid.mkdir()
    cell_count = next(iter(fields.values())).size
    record: dict[str, object] = {"id": 0, "time [s]": 0.1, "cells": cell_count}
    mappings: dict[str, list[str]] = {}
    for name, values in fields.items():
        filename = f"{name}_id000.dat"
        np.asarray(values, dtype=dtype).tofile(data / filename)
        record[f"{name} filename"] = f"./data/{filename}"
        mappings[name] = [name]
    for axis in "XYZ":
        np.arange(cell_count if axis == "X" else 1, dtype=dtype).tofile(
            grid / f"{axis}_m.dat"
        )
    info = {
        "global": {
            "snapshots": 1,
            "variables": list(fields),
            "dtype": dtype,
            "layout": "cartesian",
            "grid": {axis.lower(): f"./grid/{axis}_m.dat" for axis in "XYZ"},
            "fields": mappings,
            "Nxyz": [cell_count, 1, 1],
            "metadata": {},
        },
        "local": [record],
    }
    (root / "info.json").write_text(json.dumps(info))
    return root


def test_compute_reads_legacy_component_paths(tmp_path: Path) -> None:
    source = _dataset(tmp_path, {"H2": np.array([0.1, 0.0])})
    manifest_path = source / "info.json"
    manifest = json.loads(manifest_path.read_text())
    record = manifest["local"][0]
    record["H2"] = record.pop("H2 filename")
    manifest_path.write_text(json.dumps(manifest))
    definition = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=0.45,
        fuel={"H2": 1.0},
        oxidizer={"O2": 0.21, "N2": 0.79},
        species={"H2": -1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )

    sno.Dataset.compute(
        dataset_dir=source,
        computations=(definition,),
        dtype="float32",
        n_jobs=1,
        progress=False,
        overwrite=False,
    )

    assert (source / "data/c_id000.dat").is_file()


@pytest.mark.parametrize("interrupt_publication", [False, True])
def test_compute_overwrite_switches_arrays_and_dtype_with_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt_publication: bool,
) -> None:
    root = _dataset(tmp_path, {"H2": np.array([0.02, 0.01]), "c": np.array([0.25, 0.5])})
    manifest = root / "info.json"
    previous_manifest = manifest.read_text()
    previous_field = root / "data/c_id000.dat"
    previous_bytes = previous_field.read_bytes()
    definition = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=0.45,
        fuel={"H2": 1.0},
        oxidizer={"O2": 0.21, "N2": 0.79},
        species={"H2": -1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )
    if interrupt_publication:
        replace_path = Path.replace

        def interrupt(self: Path, destination: Path) -> Path:
            if destination == manifest:
                raise KeyboardInterrupt
            return replace_path(self, destination)

        monkeypatch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            sno.Dataset.compute(
                dataset_dir=root, computations=(definition,), dtype="float64", overwrite=True
            )
        assert manifest.read_text() == previous_manifest
        assert previous_field.read_bytes() == previous_bytes
        assert list((root / "data").glob("c_*.dat")) == [previous_field]
        return

    sno.Dataset.compute(
        dataset_dir=root, computations=(definition,), dtype="float64", overwrite=True
    )
    updated = json.loads(manifest.read_text())
    assert np.dtype(updated["global"]["component_dtypes"]["c"]) == np.dtype("float64")
    output = root / updated["local"][0]["c filename"]
    np.testing.assert_allclose(
        np.fromfile(output, dtype="float64"),
        definition.evaluate(lambda _: np.array([0.02, 0.01], dtype="float32")),
    )
    assert list((root / "data").glob("c_*.dat")) == [output]


@pytest.mark.parametrize("legacy_manifest", [False, True])
@pytest.mark.parametrize(
    ("input_dtype", "output_dtype"), [("float32", "float64"), ("float64", "float32")]
)
def test_computed_precision_survives_dataset_operations(
    tmp_path: Path, legacy_manifest: bool, input_dtype: str, output_dtype: str
) -> None:
    hydrogen = np.array([0.02, 0.01], dtype=input_dtype)
    source = _dataset(tmp_path, {"H2": hydrogen}, dtype=input_dtype)
    definition = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=0.45,
        fuel={"H2": 1.0},
        oxidizer={"O2": 0.21, "N2": 0.79},
        species={"H2": -1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )
    computed = sno.Dataset.compute(
        dataset_dir=source, computations=(definition,), dtype=output_dtype
    )
    manifest_path = computed.dataset_dir / "info.json"
    manifest = json.loads(manifest_path.read_text())
    assert np.dtype(manifest["global"]["component_dtypes"]["c"]) == np.dtype(output_dtype)
    assert manifest["global"]["dtype"] == input_dtype
    if legacy_manifest:
        del manifest["global"]["component_dtypes"]
        manifest_path.write_text(json.dumps(manifest))
    expected = np.fromfile(source / "data/c_id000.dat", dtype=output_dtype)

    packaged = sno.Dataset.package(
        dataset_dir=source,
        output_dir=tmp_path / "hdf5",
        name="probe",
        fields={"H2": "H2", "c": "c"},
    )
    with h5py.File(packaged.files[0], "r") as file:
        assert file["c"].dtype == np.dtype("float64")
        np.testing.assert_array_equal(file["c"][...].ravel(), expected)
        np.testing.assert_array_equal(file["H2"][...].ravel(), hydrogen)
        np.testing.assert_array_equal(file["grid/x_axis"][...], [0, 1])

    sno.Dataset.downsample(
        dataset_dir=source,
        output_dir=tmp_path / "filtered",
        factor=(2, 1, 1),
        filtering=sno.Filtering(mean=("c",)),
        dtype="float64",
    )
    filtered = np.fromfile(tmp_path / "filtered/data/c_id000.dat", dtype="float64")
    np.testing.assert_array_equal(filtered, [expected.mean(dtype=np.float64)])

    sno.Dataset.postprocess(
        dataset_dir=source, operations=(sno.Postprocess.mag(field="c"),)
    )
    manifest = json.loads(manifest_path.read_text())
    component = manifest["global"]["fields"]["magc"][0]
    magnitude_file = source / manifest["local"][0][f"{component} filename"]
    np.testing.assert_array_equal(
        np.fromfile(magnitude_file, dtype=input_dtype),
        np.abs(expected).astype(input_dtype),
    )

    copy = replace(definition, output="c_copy", offset=0.0, coefficients={"c": 1.0})
    sno.Dataset.compute(dataset_dir=source, computations=(copy,), dtype=output_dtype)
    np.testing.assert_array_equal(
        np.fromfile(source / "data/c_copy_id000.dat", dtype=output_dtype), expected
    )


def test_compute_reports_chunk_progress_from_zero(tmp_path: Path, monkeypatch) -> None:
    source = _dataset(tmp_path, {"H2": np.array([0.1, 0.0])})
    definition = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=0.45,
        fuel={"H2": 1.0},
        oxidizer={"O2": 0.21, "N2": 0.79},
        species={"H2": -1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )
    updates: list[int] = []

    class Reporter:
        def update(self, value=1):
            updates.append(value)

        def finish(self):
            return None

    module = importlib.import_module("stacknordic.dataset.compute")

    def start_progress(total, description):
        reporter = Reporter()
        reporter.update(0)
        return reporter

    monkeypatch.setattr(module, "start_progress", start_progress)

    sno.Dataset.compute(
        dataset_dir=source,
        computations=(definition,),
        dtype="float32",
        n_jobs=1,
        progress=True,
        overwrite=False,
    )

    assert updates == [0, 2]


def test_progress_computation_is_persisted_with_mole_reference(tmp_path: Path) -> None:
    gas = ct.Solution("h2o2.yaml")
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(
        phi=0.45,
        fuel={"H2": 1.0},
        oxidizer={"O2": 0.21, "N2": 0.79},
        basis="mole",
    )
    unburnt_h2 = gas["H2"].Y[0]
    gas.equilibrate("HP")
    burnt_h2 = gas["H2"].Y[0]
    source = _dataset(tmp_path, {"H2": np.array([unburnt_h2, burnt_h2])})
    definition = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=0.45,
        fuel={"H2": 1.0},
        oxidizer={"O2": 0.21, "N2": 0.79},
        species={"H2": 1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )

    result = sno.Dataset.compute(
        dataset_dir=source,
        computations=(definition,),
        dtype="float32",
        n_jobs=-1,
        progress=False,
        overwrite=False,
    )

    values = np.fromfile(source / "data/c_id000.dat", dtype="float32")
    np.testing.assert_allclose(values, [0.0, 1.0], atol=1.0e-6)
    assert result.fields == ("c",)
    manifest = json.loads((source / "info.json").read_text())
    assert manifest["global"]["fields"]["c"] == ["c"]
    assert manifest["global"]["metadata"]["computing"]["c"]["reference"][
        "composition_basis"
    ] == "mole"
    assert manifest["global"]["metadata"]["computing"]["c"]["reference"]["oxidizer"] == {
        "N2": 0.79,
        "O2": 0.21,
    }
    assert not tuple(source.glob(".stacknordic-compute-*"))


def test_progress_requires_a_nonempty_species_definition() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        sno.Computing.progress(
            mechanism="h2o2.yaml",
            equivalence_ratio=0.45,
            fuel={"H2": 1.0},
            oxidizer={"O2": 0.21, "N2": 0.79},
            species={},
            temperature=300.0,
            pressure=ct.one_atm,
            output="c",
        )


@pytest.mark.parametrize("memory_bytes, expected_workers", [(4 * 1024**3, 2), (1024**3, 1)])
def test_automatic_reaction_workers_match_serial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    memory_bytes: int,
    expected_workers: int,
) -> None:
    monkeypatch.setattr(resources, "available_cpus", lambda: 8)
    monkeypatch.setattr(resources, "available_memory", lambda: memory_bytes)
    gas = ct.Solution("h2o2.yaml")
    gas.TPX = 1100.0, ct.one_atm, {"H2": 2.0, "O2": 1.0, "N2": 3.76}
    fields = {name: np.full(2, gas[name].Y[0]) for name in gas.species_names}
    fields.update(T=np.full(2, gas.T), rho=np.full(2, gas.density))
    source = _dataset(tmp_path, fields)
    manifest_path = source / "info.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["local"].append(dict(manifest["local"][0], **{"id": 1, "time [s]": 0.2}))
    manifest["global"]["snapshots"] = 2
    manifest_path.write_text(json.dumps(manifest))
    definition = sno.Computing.reaction_rate(
        mechanism="h2o2.yaml",
        species={name: name for name in gas.species_names},
        temperature="T",
        density="rho",
        target="H2",
        output="source",
        units="1/s",
    )
    paths = [source / "data" / f"source_id{index:03d}.dat" for index in range(2)]
    sno.Dataset.compute(dataset_dir=source, computations=(definition,), n_jobs=1)
    serial = [path.read_bytes() for path in paths]
    result = sno.Dataset.compute(
        dataset_dir=source, computations=(definition,), overwrite=True
    )

    if "fork" not in multiprocessing.get_all_start_methods():
        expected_workers = 1
    assert result.n_jobs == expected_workers
    updated = json.loads(manifest_path.read_text())
    assert [
        (source / record["source filename"]).read_bytes() for record in updated["local"]
    ] == serial


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="requires process workers"
)
@pytest.mark.parametrize("snapshot_count", [1, 2])
def test_reaction_workers_split_snapshots_without_changing_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, snapshot_count: int
) -> None:
    module = importlib.import_module("stacknordic.dataset.compute")
    monkeypatch.setattr(module, "_CELL_BLOCK", 4)
    monkeypatch.setattr(resources, "available_cpus", lambda: 3)
    monkeypatch.setattr(resources, "available_memory", lambda: 4 * 1024**3)
    gas = ct.Solution("h2o2.yaml")
    gas.TPX = 1100.0, ct.one_atm, {"H2": 2.0, "O2": 1.0, "N2": 3.76}
    fields = {name: np.full(13, gas[name].Y[0]) for name in gas.species_names}
    fields.update(T=np.linspace(850, 1500, 13), rho=np.linspace(0.2, 0.9, 13))
    source = _dataset(tmp_path, fields)
    manifest_path = source / "info.json"
    manifest = json.loads(manifest_path.read_text())
    if snapshot_count == 2:
        second = {"id": 1, "time [s]": 0.2, "cells": 13}
        for name, values in fields.items():
            filename = f"data/{name}_id001.dat"
            np.asarray(values[::-1], dtype=np.float32).tofile(source / filename)
            second[f"{name} filename"] = filename
        manifest["local"].append(second)
        manifest["global"]["snapshots"] = snapshot_count
        manifest_path.write_text(json.dumps(manifest))
    reaction_rate = sno.Computing.reaction_rate(
        mechanism="h2o2.yaml",
        species={name: name for name in gas.species_names},
        temperature="T",
        density="rho",
        target="H2",
        output="source",
        units="1/s",
    )
    progress = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=1.0,
        fuel={"H2": 1.0},
        oxidizer={"O2": 1.0, "N2": 3.76},
        species={"H2": -1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )
    computations = (progress, reaction_rate)
    sno.Dataset.compute(dataset_dir=source, computations=computations, n_jobs=1)
    paths = [
        source / f"data/{definition.output}_id{index:03d}.dat"
        for index in range(snapshot_count)
        for definition in computations
    ]
    serial = [path.read_bytes() for path in paths]

    result = sno.Dataset.compute(
        dataset_dir=source, computations=computations, overwrite=True
    )
    assert result.n_jobs == 3
    updated = json.loads(manifest_path.read_text())
    paths = [
        source / record[f"{definition.output} filename"]
        for record in updated["local"]
        for definition in computations
    ]
    assert [path.read_bytes() for path in paths] == serial

    temperatures = fields["T"].astype(np.float32)
    temperatures[-1] = np.nan
    temperatures.tofile(source / "data/T_id000.dat")
    previous_manifest = manifest_path.read_bytes()
    with pytest.raises(ValueError, match="temperature must be finite"):
        sno.Dataset.compute(
            dataset_dir=source, computations=computations, overwrite=True
        )
    assert [path.read_bytes() for path in paths] == serial
    assert manifest_path.read_bytes() == previous_manifest
    assert not tuple(source.glob(".stacknordic-compute-*"))


def test_progress_accepts_a_weighted_species_sum(tmp_path: Path) -> None:
    gas = ct.Solution("h2o2.yaml")
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(0.45, {"H2": 1.0}, {"O2": 0.21, "N2": 0.79})
    unburnt = {name: gas[name].Y[0] for name in ("H2", "H2O")}
    gas.equilibrate("HP")
    burnt = {name: gas[name].Y[0] for name in ("H2", "H2O")}
    source = _dataset(
        tmp_path,
        {
            name: np.array([unburnt[name], burnt[name]])
            for name in ("H2", "H2O")
        },
    )
    definition = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=0.45,
        fuel={"H2": 1.0},
        oxidizer={"O2": 0.21, "N2": 0.79},
        species={"H2": -1.0, "H2O": 1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )

    sno.Dataset.compute(
        dataset_dir=source,
        computations=(definition,),
        dtype="float64",
        n_jobs=1,
        progress=False,
        overwrite=False,
    )

    np.testing.assert_allclose(
        np.fromfile(source / "data/c_id000.dat", dtype="float64"),
        [0.0, 1.0],
        atol=1.0e-8,
    )


def test_species_and_progress_reaction_rates_have_explicit_units(
    tmp_path: Path,
    monkeypatch,
) -> None:
    gas = ct.Solution("h2o2.yaml")
    gas.TPX = 1100.0, ct.one_atm, {"H2": 2.0, "O2": 1.0, "N2": 3.76}
    fields = {
        name: np.full(2, gas[name].Y[0])
        for name in gas.species_names
    }
    fields["T"] = np.full(2, gas.T)
    fields["p"] = np.full(2, gas.P)
    fields["rho"] = np.full(2, gas.density)
    source = _dataset(tmp_path, fields)
    progress = sno.Computing.progress(
        mechanism="h2o2.yaml",
        equivalence_ratio=1.0,
        fuel={"H2": 1.0},
        oxidizer={"O2": 1.0, "N2": 3.76},
        species={"H2": -1.0, "H2O": 1.0},
        temperature=300.0,
        pressure=ct.one_atm,
        output="c",
    )
    state_fields = {name: name for name in gas.species_names}
    species_rate = sno.Computing.reaction_rate(
        mechanism="h2o2.yaml",
        species=state_fields,
        temperature="T",
        pressure="p",
        target="H2",
        output="omega_H2_mass",
        units="kg/m^3/s",
    )
    progress_rate = sno.Computing.reaction_rate(
        mechanism="h2o2.yaml",
        species=state_fields,
        temperature="T",
        pressure="p",
        target=progress,
        output="omega_c",
        units="1/s",
    )
    module = importlib.import_module("stacknordic.dataset.compute")
    original = module.reaction_rate_chunks
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        yield from original(*args, **kwargs)

    monkeypatch.setattr(module, "reaction_rate_chunks", counted)

    sno.Dataset.compute(
        dataset_dir=source,
        computations=(species_rate, progress_rate),
        dtype="float64",
        n_jobs=1,
        progress=False,
        overwrite=False,
    )

    mass_rates = gas.net_production_rates * gas.molecular_weights
    expected_species = mass_rates[gas.species_index("H2")]
    expected_progress = sum(
        coefficient * mass_rates[gas.species_index(name)]
        for name, coefficient in progress.coefficients.items()
    ) / gas.density
    np.testing.assert_allclose(
        np.fromfile(source / "data/omega_H2_mass_id000.dat", dtype="float64"),
        expected_species,
    )
    np.testing.assert_allclose(
        np.fromfile(source / "data/omega_c_id000.dat", dtype="float64"),
        expected_progress,
    )
    manifest = json.loads((source / "info.json").read_text())
    metadata = manifest["global"]["metadata"]["computing"]
    assert metadata["omega_H2_mass"]["units"] == "kg/m^3/s"
    assert metadata["omega_c"]["units"] == "1/s"
    assert calls == 1
