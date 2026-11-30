from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

import stacknordic as sno
import stacknordic.openfoam.postprocess as postprocess_module
from stacknordic.openfoam.environment import _Toolchain


def _case(tmp_path: Path) -> Path:
    root = tmp_path / "case"
    (root / "constant").mkdir(parents=True)
    (root / "system").mkdir()
    (root / "0.1").mkdir()
    (root / "system/controlDict").write_text("application solver;\n")
    return root


@pytest.mark.parametrize("of_cmd_configured", (False, True))
def test_case_postprocess_runs_declared_openfoam_function(
    tmp_path: Path,
    monkeypatch,
    of_cmd_configured: bool,
) -> None:
    root = _case(tmp_path)

    esi_bin = tmp_path / "OpenCFD bin"
    foundation_bin = tmp_path / "Foundation bin"
    for directory, utility in (
        (esi_bin, "postProcess"),
        (foundation_bin, "foamPostProcess"),
    ):
        directory.mkdir()
        executable = directory / utility
        executable.write_text(
            '#!/bin/sh\n'
            'set -eu\n'
            '[ "$1" = "-case" ] && [ "$3" = "-func" ] && [ "$5" = "-time" ] || exit 2\n'
            'output="$4"\n'
            'if [ "$4" = writeCellVolumes ]; then\n'
            '    case "${0##*/}" in foamPostProcess) output=Vc ;; *) output=V ;; esac\n'
            'fi\n'
            'echo "${0##*/}" > "$2/$6/$output"\n'
        )
        executable.chmod(0o755)

    monkeypatch.setenv("PATH", f"{esi_bin}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("FOAM_APPBIN", raising=False)
    of_cmd = (
        f"export FOAM_APPBIN={shlex.quote(str(foundation_bin))}"
        if of_cmd_configured
        else None
    )
    case = sno.OpenFOAM.case(case_dir=root, of_cmd=of_cmd)
    result = case.postprocess(
        operations=(sno.Postprocess.mag(field="U"), sno.Postprocess.write_cell_volumes()),
        times=[0.1],
        n_jobs=None,
        progress=False,
        overwrite=False,
    )

    assert result.fields == ("magU", "V")
    expected = "foamPostProcess" if of_cmd_configured else "postProcess"
    assert (root / "0.1/magU").read_text().strip() == expected
    assert (root / "0.1/V").read_text().strip() == expected
    assert not (root / "0.1/Vc").exists()
    assert not (root / "0.1/mag(U)").exists()


def test_case_postprocess_rejects_nonstandard_q_field(tmp_path: Path) -> None:
    case = sno.OpenFOAM.case(case_dir=_case(tmp_path))

    with pytest.raises(ValueError, match="currently requires field='U'"):
        case.postprocess(
            operations=(sno.Postprocess.Q(field="velocity"),),
            times=[0.1],
        )


def test_missing_field_reports_openfoam_warning(tmp_path: Path, monkeypatch) -> None:
    warning = "ddt is not supported with the foamPostProcess utility"

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, warning)

    monkeypatch.setattr(_Toolchain, "postprocess_utility", lambda self: "foamPostProcess")
    monkeypatch.setattr(postprocess_module.subprocess, "run", run)
    case = sno.OpenFOAM.case(case_dir=_case(tmp_path))

    with pytest.raises(RuntimeError, match=warning):
        case.postprocess(operations=(sno.Postprocess.ddt(field="U"),), times=[0.1])
