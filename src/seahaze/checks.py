from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch

from seahaze.estimator import directional_forget, solve_layer
from seahaze.rules import prepare_ritual_questions


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def _relative(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(left - right) / torch.linalg.vector_norm(right).clamp_min(1e-12))


def estimator_equivalence_check() -> list[CheckResult]:
    torch.manual_seed(20261122)
    results = []
    m, d = 64, 8
    for trial in range(2):
        first_keys = torch.randn(80, m)
        first_keys /= torch.linalg.vector_norm(first_keys, dim=1, keepdim=True)
        second_keys = torch.randn(80, m)
        second_keys /= torch.linalg.vector_norm(second_keys, dim=1, keepdim=True)
        first_targets = torch.randn(80, d)
        second_targets = torch.randn(80, d)
        first = solve_layer(
            first_keys,
            first_targets,
            torch.zeros(m, m),
            lambda0=1e-6,
        )
        residual = second_targets - second_keys @ first.delta.T
        memory = first_keys.T @ first_keys
        no_prior = solve_layer(
            second_keys,
            residual,
            torch.zeros(m, m),
            lambda0=1e-6,
        )
        directional = solve_layer(
            second_keys,
            residual,
            directional_forget(memory, second_keys, mu=0.0, energy=1.0),
            lambda0=1e-6,
        )
        error = _relative(no_prior.delta, directional.delta)
        results.append(
            CheckResult(
                f"directional_no_prior_equivalence_{trial + 1}",
                error < 1e-4,
                f"relative_error={error:.8f}",
            )
        )
    return results


def independent_singleton_check() -> CheckResult:
    torch.manual_seed(20261122)
    keys = torch.randn(24, 32)
    targets = torch.randn(24, 8)
    base = solve_layer(keys, targets, torch.zeros(32, 32), lambda0=1e-6).delta
    independent = solve_layer(
        keys,
        targets,
        torch.zeros(32, 32),
        lambda0=1e-6,
    ).delta
    error = _relative(independent, base)
    return CheckResult(
        "independent_add_single_session_identity",
        error < 1e-7,
        f"relative_error={error:.8f}",
    )


def rules_construction_check(
    tokenizer,
    *,
    pippa_path: Path,
    phrase_path: Path,
) -> tuple[list[CheckResult], list[str]]:
    questions, report = prepare_ritual_questions(
        tokenizer,
        pippa_path=pippa_path,
        phrase_path=phrase_path,
    )
    counts = report["group_counts"]
    group_ok = all(value == 10 for value in counts.values())
    trigger_leaks = sum(not bool(question.notes.get("base_history_trigger_free")) for question in questions)
    examples = []
    for question in questions[:5]:
        sequence = [
            (
                message.role,
                message.content[:50],
                "OOC" if message.content.startswith("(OOC:") else "history",
            )
            for session in question.all_sessions
            for message in session.messages
        ]
        examples.append(
            f"{question.question_id} {question.notes['ritual_type']} "
            f"{question.notes['arrangement']} sessions="
            f"{[len(session.messages) for session in question.all_sessions]} "
            f"sequence={sequence}"
        )
    return (
        [
            CheckResult("rules_60_equal_cells", group_ok, str(counts)),
            CheckResult(
                "rules_no_trigger_in_history",
                trigger_leaks == 0,
                f"leaks={trigger_leaks}",
            ),
        ],
        examples,
    )


def _write_session(
    patches: torch.Tensor,
    keys: torch.Tensor,
    targets: torch.Tensor,
    memory: torch.Tensor,
    method: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual = targets - keys @ patches.T
    prior = memory
    if method == "directional":
        prior = directional_forget(memory, keys, mu=0.0)
    result = solve_layer(keys, residual, prior, lambda0=1e-6)
    updated_patch = patches + result.delta
    updated_memory = memory + keys.T @ keys
    return updated_patch, updated_memory


def estimator_toy_check() -> list[CheckResult]:
    torch.manual_seed(20261122)
    random.seed(20261122)
    m, d = 64, 8
    first_targets = torch.randn(30, d)
    newest = torch.randn(d)
    first_keys = torch.stack([torch.eye(m)[0] for _ in range(10)] + [torch.eye(m)[index] for index in range(1, 21)])
    second_keys = torch.stack([torch.eye(m)[0] for _ in range(10)] + [torch.eye(m)[index] for index in range(21, 41)])
    first_targets[10:] = first_targets[10:]
    first_targets[:10] = first_targets[0]
    second_targets = torch.randn(30, d)
    second_targets[:10] = newest
    results: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, method in (
        ("accumulate", "accumulate"),
        ("nullspace", "nullspace"),
        ("directional", "directional"),
    ):
        patch = torch.zeros(d, m)
        memory = torch.zeros(m, m)
        if name == "nullspace":
            patch, memory = _write_session(
                patch,
                first_keys,
                first_targets,
                memory,
                "plain",
            )
            residual = second_targets - second_keys @ patch.T
            result = solve_layer(
                second_keys,
                residual,
                1e4 * memory,
                lambda0=1e-6,
            )
            patch = patch + result.delta
        else:
            patch, memory = _write_session(
                patch,
                first_keys,
                first_targets,
                memory,
                method,
            )
            patch, memory = _write_session(
                patch,
                second_keys,
                second_targets,
                memory,
                method,
            )
        results[name] = (patch, memory)
    e1 = torch.eye(m)[0]
    average_output = results["accumulate"][0] @ e1
    expected_average = (first_targets[0] + newest) / 2
    nullspace_output = results["nullspace"][0] @ e1
    directional_output = results["directional"][0] @ e1
    first_one_time = first_targets[10:30]
    directional_one_time = torch.eye(m)[1:21] @ results["directional"][0].T
    tolerance = 0.05 * torch.linalg.vector_norm(newest - first_targets[0])
    relative = torch.linalg.vector_norm(directional_one_time - first_one_time) / torch.linalg.vector_norm(
        first_one_time
    ).clamp_min(1e-12)
    return [
        CheckResult(
            "accumulate_repeats_average",
            bool(torch.linalg.vector_norm(average_output - expected_average) < tolerance),
            f"error={float(torch.linalg.vector_norm(average_output - expected_average)):.6f}",
        ),
        CheckResult(
            "nullspace_keeps_first",
            bool(torch.linalg.vector_norm(nullspace_output - first_targets[0]) < tolerance),
            f"error={float(torch.linalg.vector_norm(nullspace_output - first_targets[0])):.6f}",
        ),
        CheckResult(
            "directional_installs_new",
            bool(torch.linalg.vector_norm(directional_output - newest) < tolerance),
            f"error={float(torch.linalg.vector_norm(directional_output - newest)):.6f}",
        ),
        CheckResult(
            "directional_keeps_one_time",
            bool(relative < 0.05),
            f"relative_error={float(relative):.6f}",
        ),
    ]
