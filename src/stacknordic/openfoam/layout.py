"""Discover stored OpenFOAM times, decompositions, and mesh files."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .io import collated_blocks

_PROCESSOR = re.compile(r"processor(\d+)$")
_COLLATED = re.compile(r"processors(\d+)(?:_(\d+)-(\d+))?$")
_VERSION = re.compile(rb"\bVersion\s*:\s*([A-Za-z0-9_.+-]+)")


@dataclass(frozen=True, slots=True)
class ProcessorSource:
    path: Path
    first_rank: int
    last_rank: int
    collated: bool


@dataclass(frozen=True, slots=True)
class TimeLayout:
    name: str
    sources: tuple[ProcessorSource, ...]


def numeric_directories(directory: Path) -> dict[float, str]:
    result: dict[float, str] = {}
    for path in directory.iterdir():
        if not path.is_dir():
            continue
        try:
            value = float(path.name)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if value in result and result[value] != path.name:
            raise ValueError(
                f"OpenFOAM directory {directory} contains duplicate physical time {value:g}"
            )
        result[value] = path.name

    return result


def _processor_groups(case_dir: Path) -> dict[int | None, tuple[ProcessorSource, ...]]:
    groups: dict[int | None, list[ProcessorSource]] = {}
    for path in case_dir.iterdir():
        if not path.is_dir():
            continue
        if match := _PROCESSOR.fullmatch(path.name):
            rank = int(match.group(1))
            groups.setdefault(None, []).append(ProcessorSource(path, rank, rank, False))
        elif match := _COLLATED.fullmatch(path.name):
            total = int(match.group(1))
            first = int(match.group(2) or 0)
            last = int(match.group(3) or total - 1)
            groups.setdefault(total, []).append(ProcessorSource(path, first, last, True))
    if not groups:
        raise FileNotFoundError(f"No processor directories were found in {case_dir}")

    return {
        total: tuple(sorted(sources, key=lambda source: source.first_rank))
        for total, sources in groups.items()
    }


def _rank_count(sources: tuple[ProcessorSource, ...]) -> int:
    expected = 0
    for source in sources:
        if source.first_rank != expected or source.last_rank < source.first_rank:
            return 0
        expected = source.last_rank + 1

    return expected


def processor_directories(case_dir: Path) -> tuple[tuple[Path, ...], int, bool]:
    groups = _processor_groups(case_dir)
    if len(groups) != 1:
        if None in groups:
            raise ValueError("case contains both processorN and collated processorsN layouts")
        raise ValueError("case contains more than one collated processor count")
    declared_count, sources = next(iter(groups.items()))
    count = _rank_count(sources)
    if declared_count is None and not count:
        raise ValueError("processor directories must be consecutively numbered from processor0")
    if declared_count is not None:
        if not count:
            raise ValueError("collated processor ranges are incomplete or overlap")
        if count != declared_count:
            raise ValueError("collated processor ranges do not cover their declared count")

    return tuple(source.path for source in sources), count, declared_count is not None


def available_layouts(case_dir: Path) -> dict[float, TimeLayout]:
    candidates: dict[float, TimeLayout] = {}
    for declared_count, sources in _processor_groups(case_dir).items():
        expected = sources[-1].last_rank + 1 if declared_count is None else declared_count
        source_times = {source: numeric_directories(source.path) for source in sources}
        for value in set().union(*source_times.values()):
            present = tuple(source for source in sources if value in source_times[source])
            if not expected or _rank_count(present) != expected:
                continue
            spellings = {source_times[source][value] for source in present}
            if len(spellings) != 1:
                raise ValueError(f"[StackNordic] processor data uses inconsistent names for time {value:g}")
            if value in candidates:
                raise ValueError(f"[StackNordic] multiple complete decompositions exist at t={value:g}")
            candidates[value] = TimeLayout(spellings.pop(), present)

    return dict(sorted(candidates.items()))


def banner_versions(payload: bytes) -> tuple[str, ...]:
    return tuple(value.decode("ascii", errors="replace") for value in _VERSION.findall(payload))


def source_identity(case_dir: Path, processors: tuple[Path, ...]) -> tuple[str, tuple[str, ...]]:
    initial_directory = processors[0] / "0"
    candidates = [case_dir / "system/controlDict"]
    candidates.extend(initial_directory / field for field in ("U", "p", "T"))
    headers = []
    for path in candidates:
        if path.is_file():
            with path.open("rb") as stream:
                headers.append(stream.read(8192))

    payload = b"\n".join(headers)
    lowered = payload.lower()
    if b"openfoam.org" in lowered or b"openfoam foundation" in lowered:
        family = "foundation"
    elif b"openfoam.com" in lowered:
        family = "esi"
    else:
        family = "unknown"

    return family, tuple(sorted(set(banner_versions(payload))))


def mesh_file(directory: Path, time_value: float, name: str) -> Path:
    for value, spelling in sorted(numeric_directories(directory).items(), reverse=True):
        if value <= time_value:
            path = directory / spelling / "polyMesh" / name
            if path.is_file():
                return path
    constant = directory / "constant/polyMesh" / name
    if constant.is_file():
        return constant

    raise FileNotFoundError(
        f"[StackNordic] {name} is unavailable for {directory.name} at t={time_value:g}"
    )


def has_time_local_mesh(directory: Path, time_value: float) -> bool:
    return any(
        value <= time_value and (directory / name / "polyMesh").is_dir()
        for value, name in numeric_directories(directory).items()
    )


def processor_payloads(source: ProcessorSource, path: Path) -> Iterator[tuple[int, bytes]]:
    if not source.collated:
        yield source.first_rank, path.read_bytes()
        return
    expected = set(range(source.first_rank, source.last_rank + 1))
    seen: set[int] = set()
    rank_offset: int | None = None
    for rank, payload in collated_blocks(path):
        if rank_offset is None:
            if rank == source.first_rank:
                rank_offset = 0
            elif rank == 0:
                rank_offset = source.first_rank
            else:
                raise ValueError(f"[StackNordic] {path} does not start at its declared processor range")
        rank += rank_offset
        if rank not in expected or rank in seen:
            raise ValueError(f"[StackNordic] {path} does not contain its declared processor range")
        seen.add(rank)
        yield rank, payload
    if seen != expected:
        raise ValueError(f"[StackNordic] {path} does not contain its declared processor range")
