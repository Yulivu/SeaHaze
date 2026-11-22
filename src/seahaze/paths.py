from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _first_env(*names: str) -> Path | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return Path(value).expanduser()
    return None


@dataclass(frozen=True)
class ProjectPaths:
    code_root: Path
    project_data: Path
    raw_data: Path
    shared_weights: Path

    @classmethod
    def from_env(cls) -> ProjectPaths:
        code_root = _first_env("CODE_ROOT") or Path(__file__).resolve().parents[2]
        project_data = _first_env("PROJECT_DATA", "RESEARCH_PROJECT_DATA")
        if project_data is None:
            local = code_root / "assets" / "local"
            project_data = local if local.exists() else code_root
        raw_data = _first_env("RAW_DATA", "RESEARCH_DATA_ROOT")
        if raw_data is None:
            raw_data = project_data / "data" / "raw"
        shared_weights = _first_env("SHARED_WEIGHTS", "RESEARCH_MODEL_ROOT")
        if shared_weights is None:
            shared_weights = project_data / "models"
        return cls(
            code_root=code_root,
            project_data=project_data,
            raw_data=raw_data,
            shared_weights=shared_weights,
        )

    def ensure_runtime_dirs(self) -> None:
        for path in (
            self.project_data / "data" / "staging",
            self.project_data / "data" / "processed",
            self.project_data / "models",
            self.project_data / "envs",
            self.project_data / "runs",
            self.project_data / "checkpoints",
            self.project_data / "logs",
            self.project_data / "cache",
            self.project_data / "artifacts",
        ):
            path.mkdir(parents=True, exist_ok=True)

    def run_dir(self, stage: str, run_id: str) -> Path:
        return self.project_data / "runs" / f"stage_{stage.lower()}" / run_id

    def smoke_dir(self, run_id: str) -> Path:
        return self.project_data / "runs" / "smoke" / run_id


def configure_runtime_environment(paths: ProjectPaths) -> dict[str, str]:
    values = {
        "UV_CACHE_DIR": str(paths.project_data / "cache" / "uv"),
        "UV_PYTHON_INSTALL_DIR": str(paths.project_data / "python"),
        "UV_PROJECT_ENVIRONMENT": str(paths.project_data / "envs" / "acl-seahaze"),
        "HF_HOME": str(paths.project_data / "cache" / "huggingface"),
        "TORCH_HOME": str(paths.project_data / "cache" / "torch"),
        "XDG_CACHE_HOME": str(paths.project_data / "cache" / "xdg"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "24"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "24"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "24"),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS", "24"),
    }
    os.environ.update(values)
    return values
