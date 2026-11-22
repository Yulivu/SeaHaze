from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch


def ridge_scale(gram: torch.Tensor, lambda0: float) -> float:
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("Gram matrix must be square")
    trace = torch.trace(gram).clamp_min(1e-12)
    scale = (gram.square().sum() / trace).clamp_min(1e-12)
    return float(lambda0 * scale)


def directional_forget(
    memory: torch.Tensor,
    keys: torch.Tensor,
    mu: float = 0.0,
    energy: float = 0.99,
    eps: float = 1e-6,
) -> torch.Tensor:
    if memory.ndim != 2 or memory.shape[0] != memory.shape[1]:
        raise ValueError("memory must be square")
    if keys.ndim != 2 or keys.shape[1] != memory.shape[0]:
        raise ValueError("keys must have shape (n, m)")
    if not 0 <= mu <= 1:
        raise ValueError("mu must be in [0, 1]")
    if not torch.isfinite(memory).all() or not torch.isfinite(keys).all():
        raise FloatingPointError("Nonfinite estimator input")
    if not torch.any(memory):
        return torch.zeros_like(memory)
    _, singular, vh = torch.linalg.svd(keys.float(), full_matrices=False)
    total = singular.square().sum()
    if not torch.isfinite(total) or float(total) <= 0:
        return memory.clone()
    fraction = singular.square().cumsum(0) / total
    rank = int((fraction < energy).sum().item()) + 1
    basis = vh[:rank].T
    rv = memory @ basis
    small = basis.T @ rv
    values, vectors = torch.linalg.eigh((small + small.T) / 2)
    keep = values > eps * values.max().clamp_min(1e-30)
    if not torch.any(keep):
        return memory.clone()
    inverse = (vectors[:, keep] / values[keep]) @ vectors[:, keep].T
    adjusted = memory - (1 - mu) * rv @ inverse @ rv.T
    return (adjusted + adjusted.T) / 2


def memory_tilde(
    memory: torch.Tensor,
    keys: torch.Tensor,
    method: str,
) -> torch.Tensor:
    if method == "accumulate":
        return memory
    if method == "nullspace_hard":
        return 1e4 * memory
    if method == "no_prior":
        return torch.zeros_like(memory)
    if method == "global_forget_0.5":
        return 0.5 * memory
    if method == "global_forget_0.9":
        return 0.9 * memory
    if method == "directional_forget":
        return directional_forget(memory, keys, mu=0.0)
    if method == "patchkv":
        return torch.zeros_like(memory)
    raise ValueError(f"Unknown estimator method: {method}")


@dataclass
class SolveResult:
    delta: torch.Tensor
    lambda_value: float
    fallback: str | None = None


def solve_layer(
    keys: torch.Tensor,
    targets: torch.Tensor,
    memory: torch.Tensor,
    *,
    lambda0: float,
) -> SolveResult:
    h = keys.float()
    e = targets.float()
    if h.ndim != 2 or e.ndim != 2 or h.shape[0] != e.shape[0]:
        raise ValueError("keys and targets must be row-aligned matrices")
    gram = h.T @ h
    alpha = ridge_scale(gram, lambda0)
    matrix = gram + memory.float()
    matrix = (matrix + matrix.T) / 2
    matrix.diagonal().add_(alpha)
    rhs = h.T @ e
    fallback: str | None = None
    try:
        factor = torch.linalg.cholesky(matrix)
        solved = torch.cholesky_solve(rhs, factor)
    except torch.linalg.LinAlgError:
        fallback = "float64_solve"
        matrix64 = matrix.double()
        rhs64 = rhs.double()
        try:
            factor = torch.linalg.cholesky(matrix64)
            solved = torch.cholesky_solve(rhs64, factor).float()
        except torch.linalg.LinAlgError:
            fallback = "float64_lstsq"
            solved = torch.linalg.lstsq(matrix64, rhs64).solution.float()
    if not torch.isfinite(solved).all():
        raise FloatingPointError("Nonfinite patch solution")
    return SolveResult(delta=solved.T.contiguous(), lambda_value=alpha, fallback=fallback)


@dataclass
class EstimatorMemory:
    dimensions: dict[int, int]
    storage: str = "cpu"
    values: dict[int, torch.Tensor] = field(default_factory=dict)

    def get(self, layer: int, device: torch.device) -> torch.Tensor:
        value = self.values.get(layer)
        if value is None:
            size = self.dimensions[layer]
            dtype = torch.float32
            if self.storage == "cpu":
                value = torch.zeros(size, size, dtype=dtype)
                self.values[layer] = value
            else:
                value = torch.zeros(size, size, dtype=dtype, device=device)
                self.values[layer] = value
        return value.to(device=device, dtype=torch.float32, non_blocking=True)

    @torch.no_grad()
    def update(self, layer: int, keys: torch.Tensor) -> None:
        device = keys.device
        previous = self.get(layer, device)
        gram = keys.float().T @ keys.float()
        updated = previous + gram
        target = self.values.get(layer)
        if self.storage == "cpu" and target is not None:
            target.copy_(updated.cpu())
        else:
            self.values[layer] = updated.detach()
        del gram, updated

    def bytes_used(self) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in self.values.values())

    def to(self, device: torch.device) -> EstimatorMemory:
        self.values = {layer: tensor.to(device=device, dtype=torch.float32) for layer, tensor in self.values.items()}
        self.storage = str(device)
        return self


def update_statistics(
    memory: torch.Tensor,
    keys: torch.Tensor,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    gram = keys.float().T @ keys.float()
    if transform is not None:
        gram = transform(gram)
    return memory + gram
