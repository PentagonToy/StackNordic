from pathlib import Path

import pytest

from stacknordic.dataset._output import publish_directory


def test_overwrite_restores_previous_output_after_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = tmp_path / "stage"
    destination = tmp_path / "dataset"
    stage.mkdir()
    destination.mkdir()
    (destination / "info.json").write_text("previous dataset")

    def interrupt(self: Path, target: Path) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        publish_directory(stage, destination, overwrite=True)

    assert (destination / "info.json").read_text() == "previous dataset"
    assert not list(tmp_path.glob(".stacknordic-previous-*"))
