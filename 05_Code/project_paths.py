from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    code_dir: Path
    data_dir: Path
    output_dir: Path
    packaged: bool


def resolve_project_paths(script_file: str | Path) -> ProjectPaths:
    """Resolve the packaged input and output directories."""

    code_dir = Path(script_file).resolve().parent
    packaged_data = code_dir.parent / "04_Source_Data"
    if (packaged_data / "locked_hr_data.csv").exists():
        data_dir = packaged_data
        default_output = code_dir.parent / "Reproduced_Outputs"
        packaged = True
    else:
        data_dir = code_dir
        default_output = code_dir / "outputs"
        packaged = False

    output_override = os.environ.get("RCC_META_OUTPUT_DIR", "").strip()
    output_dir = Path(output_override).expanduser().resolve() if output_override else default_output
    output_dir.mkdir(parents=True, exist_ok=True)
    return ProjectPaths(
        code_dir=code_dir,
        data_dir=data_dir.resolve(),
        output_dir=output_dir.resolve(),
        packaged=packaged,
    )
