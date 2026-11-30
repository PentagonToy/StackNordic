"""OpenFOAM runtime selection."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

_FIND_POSTPROCESS = """\
if [ -n "${FOAM_APPBIN:-}" ]; then
    for utility in foamPostProcess postProcess; do
        executable="$FOAM_APPBIN/$utility"
        if [ -f "$executable" ] && [ -x "$executable" ]; then
            echo "$executable"
            exit 0
        fi
    done
fi
for utility in postProcess foamPostProcess; do
    if command -v "$utility"; then
        exit 0
    fi
done
echo 'Activate OpenFOAM to make foamPostProcess or postProcess available.' >&2
exit 127
"""


@dataclass(frozen=True, slots=True)
class _Toolchain:
    command: str | None
    shell: str

    def wrap(self, command: tuple[str, ...]) -> tuple[str, ...]:
        if self.command is None:
            return command
        payload = shlex.join(command)
        words = tuple(shlex.split(self.command))
        if words and Path(words[0]).name == "openfoam":
            return (*words, "-c", payload)
        return (self.shell, "-lc", f"{self.command} && {payload}")

    def postprocess_utility(self) -> str:
        """Resolve the utility inside the active OpenFOAM environment."""

        result = subprocess.run(
            self.wrap(("sh", "-c", _FIND_POSTPROCESS)),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines = result.stdout.strip().splitlines()
        if result.returncode or not lines:
            detail = "\n".join(lines[-20:]) or "The OpenFOAM environment produced no output."
            raise RuntimeError(
                f"[StackNordic] Could not find the OpenFOAM post-processing utility.\n{detail}"
            )

        return lines[-1]


def _normalise_command(of_cmd: str | None) -> str | None:
    if of_cmd is None:
        return None
    value = of_cmd.strip()
    if not value:
        raise ValueError("of_cmd must not be empty")
    if "/" in value and not any(character.isspace() for character in value):
        return f"module load {shlex.quote(value)}"
    return value


def toolchain(*, of_cmd: str | None = None, shell: str = "bash") -> _Toolchain:
    """Create one case-local OpenFOAM toolchain."""
    if not shell.strip():
        raise ValueError("shell must not be empty")
    return _Toolchain(_normalise_command(of_cmd), shell)


def __dir__() -> list[str]:
    return []
