from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import stacknordic as sno

GRID = {axis: f"grid/{axis}_axis" for axis in "xyz"}
FIELDS = {"T": "T_K", "rho": "RHO", "U": "U", "H2O": "species_fields/H2O"}


def _snapshot(path: Path, *, shift=0.0, x_shift=0.0, omit_water=False) -> np.ndarray:
    values = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    with h5py.File(path, "w") as file:
        for axis, size in zip("xyz", (4, 3, 2), strict=True):
            file[GRID[axis]] = np.arange(size) + 0.5 + (x_shift if axis == "x" else 0)
        file["T_K"] = 300 + values + shift
        file["RHO"] = np.ones_like(values)
        file["U"] = np.stack((values, 2 * values, 3 * values), axis=-1)
        if not omit_water:
            file["species_fields/H2O"] = values / 24
    return values


def test_import_hdf5_keeps_times_components_and_grid_through_the_dataset_pipeline(tmp_path):
    early, late = tmp_path / "eth0.h5", tmp_path / "eth1.h5"
    values = _snapshot(early)
    _snapshot(late, shift=100)

    imported = sno.Dataset.import_hdf5(
        source={0.2: late, 0.1: early},
        output_dir=tmp_path / "imported",
        fields=FIELDS,
        grid=GRID,
        dtype="float64",
        metadata={"inlet_phi": 0.50},
    )

    assert isinstance(imported, sno.ImportedDataset)
    assert imported.sources == (early, late)
    assert imported.times == (0.1, 0.2)
    assert imported.fields == tuple(FIELDS)
    info = json.loads((imported.output_dir / "info.json").read_text())
    assert info["global"]["Nxyz"] == [4, 3, 2]
    assert info["global"]["metadata"]["inlet_phi"] == 0.5
    assert info["global"]["fields"]["U"] == ["U_x", "U_y", "U_z"]
    np.testing.assert_array_equal(
        np.fromfile(imported.output_dir / info["local"][1]["T filename"]),
        (400 + values).ravel(),
    )
    np.testing.assert_array_equal(
        np.fromfile(imported.output_dir / info["local"][0]["U_y filename"]),
        (2 * values).ravel(),
    )

    progress = sno.ProgressComputation(
        output="c",
        coefficients={"H2O": 1.0},
        offset=0.0,
        weights={"H2O": 1.0},
        mechanism="h2o2.yaml",
        equivalence_ratio=0.5,
        fuel={"H2": 1.0},
        oxidizer={"O2": 1.0},
        temperature=300.0,
        pressure=101325.0,
    )
    assert imported.compute(computations=(progress,)).fields == ("c",)
    result = imported.downsample(
        output_dir=tmp_path / "filtered",
        factor=(2, 1, 1),
        filtering=sno.Filtering(mean=("T", "c")),
    )
    assert result.snapshots == 2
    filtered = json.loads((result.output_dir / "info.json").read_text())
    np.testing.assert_array_equal(
        np.fromfile(result.output_dir / filtered["local"][0]["T filename"], dtype="float32"),
        (300 + values).reshape(2, 3, 2, 2).mean(axis=-1).ravel(),
    )
    packaged = sno.Dataset.package(
        dataset_dir=imported.output_dir,
        output_dir=tmp_path / "packed",
        name="eth",
        fields={"U": "fields/U"},
    )
    with h5py.File(packaged.files[0], "r") as file:
        np.testing.assert_array_equal(file["fields/U"][..., 2], 3 * values)


@pytest.mark.parametrize(
    ("snapshot_options", "message"),
    [
        ({"x_shift": 0.25}, "grid differs"),
        ({"omit_water": True}, "missing HDF5 dataset"),
    ],
)
def test_import_hdf5_keeps_existing_dataset_when_a_late_snapshot_fails(
    tmp_path, snapshot_options, message
):
    early, late = tmp_path / "eth0.h5", tmp_path / "eth1.h5"
    _snapshot(early)
    _snapshot(late, **snapshot_options)
    output = tmp_path / "existing"
    previous = sno.Dataset.import_hdf5(
        source=early, time=0.0, output_dir=output, fields=FIELDS, grid=GRID
    )
    manifest = output / "info.json"
    original = manifest.read_bytes()

    with pytest.raises(ValueError, match=message):
        sno.Dataset.import_hdf5(
            source={0.1: early, 0.2: late},
            output_dir=output,
            fields=FIELDS,
            grid=GRID,
            overwrite=True,
        )

    assert previous.snapshots == 1
    assert manifest.read_bytes() == original
    assert not list(tmp_path.glob(".stacknordic-import-*"))


def test_import_hdf5_validates_explicit_time_and_protects_the_source(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    source = archive / "eth.h5"
    _snapshot(source)
    with pytest.raises(ValueError, match="finite physical time"):
        sno.Dataset.import_hdf5(
            source=source, output_dir=tmp_path / "out", fields=FIELDS, grid=GRID
        )
    with pytest.raises(ValueError, match="must not replace"):
        sno.Dataset.import_hdf5(
            source=source,
            time=0.0,
            output_dir=archive,
            fields=FIELDS,
            grid=GRID,
            overwrite=True,
        )
    assert source.is_file()
