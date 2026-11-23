from __future__ import annotations

import csv
import io
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUStatus:
    index: int
    uuid: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_percent: int
    compute_pids: tuple[int, ...]

    @property
    def exclusive_free(self) -> bool:
        return self.memory_used_mib <= 1_024 and not self.compute_pids

    def has_headroom(self, min_free_mib: int) -> bool:
        return self.memory_total_mib - self.memory_used_mib >= min_free_mib


def _nvidia_csv(args: list[str]) -> str:
    return subprocess.check_output(["nvidia-smi", *args], text=True).strip()


def query_gpus() -> list[GPUStatus]:
    gpu_text = _nvidia_csv(
        [
            "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    apps_text = _nvidia_csv(
        [
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader",
        ]
    )
    pids: dict[str, list[int]] = {}
    if apps_text:
        for row in csv.reader(io.StringIO(apps_text)):
            if len(row) < 2:
                continue
            uuid = row[0].strip()
            try:
                pid = int(row[1].strip())
            except ValueError:
                continue
            pids.setdefault(uuid, []).append(pid)
    statuses = []
    for row in csv.reader(io.StringIO(gpu_text)):
        index, uuid, used, total, utilization = [value.strip() for value in row]
        statuses.append(
            GPUStatus(
                index=int(index),
                uuid=uuid,
                memory_used_mib=int(used),
                memory_total_mib=int(total),
                utilization_percent=int(utilization),
                compute_pids=tuple(pids.get(uuid, [])),
            )
        )
    return statuses


def select_allowed_gpu(
    statuses: list[GPUStatus],
    *,
    preferred: tuple[int, ...] = (1, 0),
    min_free_mib: int = 24_000,
    allow_shared: bool = True,
) -> GPUStatus:
    allowed = {0, 1}
    available = {}
    for status in statuses:
        if status.index not in allowed:
            continue
        if allow_shared and status.has_headroom(min_free_mib):
            available[status.index] = status
        elif not allow_shared and status.exclusive_free:
            available[status.index] = status
    for index in preferred:
        if index in available:
            return available[index]
    if available:
        return max(
            available.values(),
            key=lambda status: status.memory_total_mib - status.memory_used_mib,
        )
    raise RuntimeError("No allowed GPU with sufficient headroom (GPU0/GPU1); do not preempt other jobs")
