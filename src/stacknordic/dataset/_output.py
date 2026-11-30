"""Publish staged datasets while retaining the previous output on failure."""

from __future__ import annotations

import fcntl
import json
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from ._manifest import component_file


def preserve_source(source: Path, destination: Path) -> None:
    if source.is_relative_to(destination):
        raise ValueError(f"[StackNordic] output must not replace its input: {destination}")


def publish_directory(stage: Path, destination: Path, *, overwrite: bool) -> None:
    if not overwrite or not destination.is_dir():
        stage.replace(destination)
        return

    backup = Path(tempfile.mkdtemp(prefix=".stacknordic-previous-", dir=destination.parent))
    previous = backup / destination.name
    try:
        destination.rename(previous)
    except BaseException:
        backup.rmdir()
        raise
    try:
        stage.replace(destination)
    except BaseException:
        try:
            previous.rename(destination)
        except OSError as error:
            raise RuntimeError(f"[StackNordic] previous output retained at {previous}") from error
        backup.rmdir()
        raise
    shutil.rmtree(backup)


def publish_fields(
    root: Path,
    stage: Path,
    previous_manifest: str,
    info: dict[str, object],
    *,
    fields: Iterable[tuple[dict[str, object], str, Path]],
    mappings: Mapping[str, tuple[str, ...]],
    dtype: str,
) -> None:
    global_info = info["global"]
    current = global_info["fields"]
    obsolete = {component for name in mappings for component in current.get(name, ())}
    current.update({name: list(components) for name, components in mappings.items()})
    global_info["variables"] = [component for names in current.values() for component in names]
    obsolete.difference_update(global_info["variables"])
    component_dtypes = global_info.setdefault("component_dtypes", {})
    for component in obsolete:
        component_dtypes.pop(component, None)
    component_dtypes.update(
        (component, dtype) for components in mappings.values() for component in components
    )
    superseded: set[Path] = set()
    for record in info["local"]:
        for component in obsolete:
            filename = record.pop(f"{component} filename", None)
            if filename is None and isinstance(record.get(component), str):
                filename = record.pop(component)
            if filename is not None:
                superseded.add(root / filename)

    manifest = root / "info.json"
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)
    published: list[Path] = []
    with (root / ".stacknordic-fields.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if manifest.read_text(encoding="utf-8") != previous_manifest:
            raise RuntimeError("[StackNordic] dataset changed while computing fields; retry")
        try:
            for record, component, path in fields:
                try:
                    superseded.add(root / component_file(record, component))
                except KeyError:
                    pass
                destination = data_dir / path.name
                if destination.exists() or destination.is_symlink():
                    destination = data_dir / f"{path.stem}_{stage.name[1:]}{path.suffix}"
                path.replace(destination)
                published.append(destination)
                record[f"{component} filename"] = f"./data/{destination.name}"

            temporary = stage / "info.json"
            temporary.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")
            temporary.replace(manifest)
        except BaseException:
            if manifest.read_text(encoding="utf-8") == previous_manifest:
                for path in published:
                    path.unlink(missing_ok=True)
            raise

        if superseded and data_dir.resolve() == data_dir:
            for record in info["local"]:
                for component in global_info["variables"]:
                    filename = record.get(f"{component} filename", record.get(component))
                    if isinstance(filename, str):
                        superseded.discard(root / filename)
            for path in superseded:
                if path.parent == data_dir:
                    path.unlink(missing_ok=True)
