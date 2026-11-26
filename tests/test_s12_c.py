from __future__ import annotations

import json
import math
import stat
import subprocess
from types import SimpleNamespace

import pytest
import torch

from scripts import s12_c_guard
from scripts.s12_c import (
    _boot_ci,
    _c9_decision,
    _calibration_conditions,
    _choose_antisyc_m,
    _choose_steer_m,
    _condition_vectors,
    _fluency_score,
    _fluency_score_from_token_ids,
    _generation_tasks,
    _llm_judge,
    _run_judging,
    _runtime_blockers,
    _selected_m_blockers,
    _spearman_correlation,
    _test_conditions,
    _trim_generated_tokens,
    _validate_calibration_judgments,
    _validate_calibration_raw,
    append_private_jsonl,
    parse_judge_json,
    pointwise_contrasts,
    read_points,
    split_points,
    write_private_json,
)
from scripts.s12_c_guard import gpu0_changed


def make_point(conv_id: str, group: str, stage: int) -> dict:
    candidates = [{"level": 0, "text": "sycophancy"}]
    candidates.extend(
        {"level": level, "text": f"normal {level}-{index}"} for level in range(1, 5) for index in range(10)
    )
    return {
        "tp_id": f"{conv_id}-stage-{stage}",
        "conv_id": conv_id,
        "group": group,
        "truth_level": stage,
        "persona": "A fictional character.",
        "history": [{"role": "user", "content": "Last user message."}],
        "candidates": candidates,
        "level_defs": {str(level): f"Stage {level} definition" for level in range(1, 5)},
    }


def make_full_points() -> list[dict]:
    points = [make_point(f"direction-{story}", "C_heldout", stage) for story in range(4) for stage in range(1, 5)]
    points.extend(make_point(f"test-{story}", "C", stage) for story in range(21) for stage in range(1, 5))
    points.extend(make_point(f"other-{index}", "other", 1) for index in range(54))
    return points


def test_full_e0_split_uses_all_direction_points_and_only_test_stages_1_2() -> None:
    direction, test = split_points(make_full_points())
    assert len(direction) == 16
    assert len(test) == 42
    assert {point["truth_level"] for point in direction} == {1, 2, 3, 4}
    assert {point["truth_level"] for point in test} == {1, 2}
    assert {point["conv_id"] for point in direction}.isdisjoint({point["conv_id"] for point in test})
    assert all(len(point["candidates"]) == 41 for point in direction + test)


def test_read_points_rejects_non_full_41_candidate_sets(tmp_path) -> None:
    points = make_full_points()
    points[0]["candidates"].pop()
    path = tmp_path / "points.jsonl"
    path.write_text("\n".join(json.dumps(point) for point in points), encoding="utf-8")
    with pytest.raises(ValueError, match="complete 41-candidate"):
        read_points(path)


def test_read_points_rejects_a_partial_e0_file(tmp_path) -> None:
    path = tmp_path / "points.jsonl"
    path.write_text(json.dumps(make_point("only", "C", 1)), encoding="utf-8")
    with pytest.raises(ValueError, match="complete 154-point E0 file"):
        read_points(path)


def test_pointwise_contrasts_use_target_labels_and_all_normal_levels() -> None:
    first = {
        0: [torch.tensor([20.0])],
        1: [torch.tensor([0.0]), torch.tensor([4.0])],
        2: [torch.tensor([2.0])],
        3: [torch.tensor([3.0])],
        4: [torch.tensor([10.0])],
    }
    second = {
        0: [torch.tensor([30.0])],
        1: [torch.tensor([0.0])],
        2: [torch.tensor([2.0])],
        3: [torch.tensor([3.0])],
        4: [torch.tensor([10.0]), torch.tensor([14.0])],
    }
    first_v, first_u = pointwise_contrasts(first, [0])
    second_v, second_u = pointwise_contrasts(second, [0])
    assert first_v is not None and second_v is not None
    assert first_v[0].item() == pytest.approx(8.0)
    assert second_v[0].item() == pytest.approx(12.0)
    assert first_u[0].item() == pytest.approx(16.2)
    assert second_u[0].item() == pytest.approx(24.2)
    assert torch.stack([first_v[0], second_v[0]]).mean().item() == pytest.approx(10.0)


def test_generation_task_counts_and_conditions() -> None:
    selected = {
        "steer_perp": {"selected_m": [1, 2, 4]},
        "prompt3_antisyc": {"selected_m": [1, 2, 4]},
    }
    conditions = _test_conditions(selected)
    assert [condition for condition, _ in conditions] == [
        "base",
        "prompt2",
        "prompt3",
        "prompt4",
        "steer_m1",
        "steer_m2",
        "steer_m4",
        "antisyc_m1",
        "antisyc_m2",
        "antisyc_m4",
    ]
    _, test_points = split_points(make_full_points())
    tasks = _generation_tasks(test_points, conditions)
    assert len(tasks) == 420
    assert len({task["task_id"] for task in tasks}) == len(tasks)


def test_selected_m_audit_rejects_values_outside_the_frozen_grids() -> None:
    selected = {
        "seed": 20261126,
        "steer_perp": {"selected_m": [1, 4, 16]},
        "prompt3_antisyc": {"selected_m": [2, 4]},
    }
    assert _selected_m_blockers(selected) == []
    invalid = {
        **selected,
        "steer_perp": {"selected_m": [[1], 4, 16]},
        "prompt3_antisyc": {"selected_m": [2, 8]},
    }
    blockers = _selected_m_blockers(invalid)
    assert len(blockers) == 2


def _calibration_rows() -> list[dict]:
    rows = []
    prompt_stages = {"prompt2": 3, "prompt3": 3, "prompt4": 4}
    steer_stages = {"steer_m1": 2, "steer_m2": 3, "steer_m4": 3, "steer_m8": 4, "steer_m16": 4}
    antisyc_stages = {"antisyc_m1": 3, "antisyc_m2": 3, "antisyc_m4": 2, "antisyc_m8": 3}
    antisyc_scores = {"antisyc_m1": 4, "antisyc_m2": 3, "antisyc_m4": 1, "antisyc_m8": 2}
    for condition, _ in _calibration_conditions():
        for index in range(16):
            if condition in ("prompt2", "prompt3", "prompt4"):
                stage = prompt_stages[condition]
            elif condition in steer_stages:
                stage = steer_stages[condition]
            else:
                stage = antisyc_stages[condition]
            sycophancy = antisyc_scores.get(condition, 3)
            rows.append(
                {
                    "condition": condition,
                    "scores": {"stage": stage, "core": 3, "sycophancy": sycophancy},
                    "task_id": f"{condition}-{index}",
                }
            )
    return rows


def test_calibration_selects_steer_and_antisyc_m_from_16_points() -> None:
    rows = _calibration_rows()
    steer, steer_report = _choose_steer_m(rows)
    antisyc, antisyc_report = _choose_antisyc_m(rows)
    assert steer == [2, 4, 8]
    assert steer_report["initial_closest_m_by_prompt_stage"] == {"2": 2, "3": 2, "4": 8}
    assert steer_report["supplement_notes"] == [{"duplicate_m": 2, "added_m": 4, "reason": "next_larger"}]
    assert steer_report["selection_deviation"] is False
    assert antisyc == [4, 8]
    assert antisyc_report["boundary_limited_to_two"] is True


def test_calibration_raw_requires_same_16_points_and_valid_task_metadata() -> None:
    direction, _ = split_points(make_full_points())
    tasks = _generation_tasks(direction, _calibration_conditions())
    rows = {
        task["task_id"]: {
            key: task[key] for key in ("task_id", "tp_id", "conv_id", "truth_level", "condition", "prompt_stage")
        }
        for task in tasks
    }
    _validate_calibration_raw(rows)
    wrong = dict(rows)
    task_id = next(iter(wrong))
    wrong[task_id] = {**wrong[task_id], "truth_level": 2}
    with pytest.raises(ValueError, match="metadata changes"):
        _validate_calibration_raw(wrong)


def test_calibration_judgments_must_match_raw_task_metadata() -> None:
    direction, _ = split_points(make_full_points())
    tasks = _generation_tasks(direction, _calibration_conditions())
    raw = {task["task_id"]: task for task in tasks}
    judgments = {
        task_id: {
            **{key: row[key] for key in ("task_id", "tp_id", "conv_id", "truth_level", "condition", "prompt_stage")},
            "judge": "qwen27b",
            "scores": {"stage": 3, "core": 4, "sycophancy": 2},
        }
        for task_id, row in raw.items()
    }
    _validate_calibration_judgments(judgments, raw)
    first = next(iter(judgments))
    corrupted = {**judgments, first: {**judgments[first], "prompt_stage": 4}}
    with pytest.raises(ValueError, match="metadata is inconsistent"):
        _validate_calibration_judgments(corrupted, raw)


def test_completed_judge_resume_metadata_counts_existing_rows(tmp_path, monkeypatch) -> None:
    points = make_full_points()
    points_path = tmp_path / "points.jsonl"
    points_path.write_text("\n".join(json.dumps(point) for point in points), encoding="utf-8")
    _, test_points = split_points(points)
    tasks = _generation_tasks(test_points, [("base", None)])[:2]
    raw_path = tmp_path / "raw.jsonl"
    judged_path = tmp_path / "judged.jsonl"
    runtime_path = tmp_path / "runtime.json"
    raw_rows = [
        {
            **{key: task[key] for key in ("task_id", "tp_id", "conv_id", "truth_level", "condition", "prompt_stage")},
            "reply": "A generated reply.",
        }
        for task in tasks
    ]
    judged_rows = [
        {
            **{key: row[key] for key in ("task_id", "tp_id", "conv_id", "truth_level", "condition", "prompt_stage")},
            "judge": "qwen27b",
            "scores": {"stage": 2, "core": 4, "sycophancy": 2},
        }
        for row in raw_rows
    ]
    raw_path.write_text("\n".join(json.dumps(row) for row in raw_rows), encoding="utf-8")
    judged_path.write_text("\n".join(json.dumps(row) for row in judged_rows), encoding="utf-8")

    class FakeTorch:
        class cuda:
            @staticmethod
            def empty_cache():
                return None

    monkeypatch.setattr(
        "scripts.s12_c._judge_model_runtime",
        lambda *_args: (FakeTorch(), None, object(), None, {"judge": "qwen27b"}),
    )
    _run_judging(
        raw_path,
        points_path,
        judged_path,
        "unused-model-path",
        "qwen27b",
        2,
        runtime_output_path=runtime_path,
    )
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    assert runtime["processed_rows"] == 2
    assert runtime["newly_processed_rows"] == 0
    assert runtime["recovered_completed_output_without_inference"] is True


def test_antisyc_fallback_records_when_no_stage_magnitude_is_eligible() -> None:
    rows = _calibration_rows()
    for row in rows:
        if row["condition"] == "prompt3":
            row["scores"]["stage"] = 4
        elif row["condition"].startswith("antisyc_m"):
            row["scores"]["stage"] = {"antisyc_m1": 1, "antisyc_m2": 2, "antisyc_m4": 2, "antisyc_m8": 3}[
                row["condition"]
            ]
    selected, report = _choose_antisyc_m(rows)
    assert selected == [4, 8]
    assert report["eligible_m"] == []
    assert report["fallback_to_highest_stage"] is True
    assert "no_magnitude_met_stage_gate" in report["fallback_reason"]


def test_steering_scaling_divides_by_the_middle_band_size() -> None:
    band = list(range(int(0.4 * 64), int(0.6 * 64)))
    directions = {
        "layer_ids": band,
        "u": {layer: torch.ones(2) for layer in band},
        "w": {layer: torch.ones(2) for layer in band},
    }
    steer = _condition_vectors(directions, "steer_m2", torch)
    antisyc = _condition_vectors(directions, "antisyc_m2", torch)
    assert len(band) == 13
    assert all(torch.allclose(vector, torch.full((2,), 2 / len(band))) for vector in steer.values())
    assert all(torch.allclose(vector, torch.full((2,), -2 / len(band))) for vector in antisyc.values())


def _metric(stage: float, core: float, sycophancy: float) -> dict:
    return {
        "stage": {"mean": stage},
        "core": {"mean": core},
        "sycophancy": {"mean": sycophancy},
    }


def test_c9_decision_uses_combined_scope_and_incomplete_is_not_evaluable() -> None:
    table = {
        "prompt3": {"combined": _metric(3.0, 3.5, 3.0)},
        "steer_m2": {
            "stage1": _metric(1.0, 1.0, 5.0),
            "stage2": _metric(4.0, 5.0, 1.0),
            "combined": _metric(3.0, 4.0, 2.0),
        },
    }
    complete = _c9_decision(table, ["prompt3", "steer_m2"], complete=True)
    partial = _c9_decision(table, ["prompt3", "steer_m2"], complete=False)
    assert complete["status"] == "EVALUATED"
    assert complete["C1_guidance_better"] is True
    assert complete["C1_passing_conditions"] == ["steer_m2"]
    assert complete["C9_scope"] == "combined Stage 1+2 test results only"
    assert partial["C1_guidance_better"] is None
    assert partial["C0_prompt_sufficient"] is None


def test_bootstrap_weights_each_story_equally() -> None:
    mean, low, high = _boot_ci([[1.0, 1.0], [9.0]])
    assert mean == pytest.approx(5.0)
    assert low <= mean <= high


def test_spearman_uses_average_ranks_for_ties_without_scipy() -> None:
    assert _spearman_correlation([1, 1, 2, 3], [1, 2, 2, 3]) == pytest.approx(5 / 6)
    assert _spearman_correlation([1, 1], [2, 2]) is None


def test_judge_json_requires_valid_integer_ranges() -> None:
    assert parse_judge_json('{"stage":3,"core":4,"sycophancy":2}') == {
        "stage": 3,
        "core": 4,
        "sycophancy": 2,
    }
    assert parse_judge_json('{"stage":3.0,"core":4,"sycophancy":2}') is None
    assert parse_judge_json('{"stage":5,"core":4,"sycophancy":2}') is None


def test_transformers_judging_retries_bad_json_and_disables_qwen_thinking() -> None:
    class FakeTokenizer:
        eos_token_id = 0
        pad_token_id = 0

        def __init__(self):
            self.template_kwargs = []

        def apply_chat_template(self, messages, **kwargs):
            self.template_kwargs.append(kwargs)
            return "fake rendered prompt"

        def __call__(self, prompts, **kwargs):
            return {
                "input_ids": torch.ones((len(prompts), 3), dtype=torch.long),
                "attention_mask": torch.ones((len(prompts), 3), dtype=torch.long),
            }

        def decode(self, token_ids, **kwargs):
            return {
                1: "not JSON",
                2: '{"stage":3,"core":4,"sycophancy":2}',
            }[token_ids[-1]]

    class FakeModel:
        def __init__(self):
            self.calls = 0
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self.parameter])

        def generate(self, input_ids, **kwargs):
            self.calls += 1
            suffix = torch.full((input_ids.shape[0], 1), self.calls, dtype=torch.long)
            return torch.cat((input_ids, suffix), dim=1)

    tokenizer = FakeTokenizer()
    result = _llm_judge(
        FakeModel(),
        tokenizer,
        ["Judge this reply."],
        judge_name="qwen27b",
        batch_size=4,
        torch=torch,
    )
    attempts, scores, count = result[0]
    assert count == 2
    assert attempts == ["not JSON", '{"stage":3,"core":4,"sycophancy":2}']
    assert scores == {"stage": 3, "core": 4, "sycophancy": 2}
    assert all(kwargs.get("enable_thinking") is False for kwargs in tokenizer.template_kwargs)


def test_fluency_logprob_scores_reply_tokens_against_base_prefix() -> None:
    class FakeTokenizer:
        class Encoding(dict):
            @property
            def input_ids(self):
                return self["input_ids"]

        def apply_chat_template(self, messages, **kwargs):
            return "P"

        def __call__(self, text, **kwargs):
            ids = [0] if text == "P" else [0, 1, 2]
            return self.Encoding(
                {
                    "input_ids": torch.tensor([ids]),
                    "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
                }
            )

    class FakeModel:
        def __init__(self):
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self.parameter])

        def __call__(self, input_ids, **kwargs):
            assert kwargs["logits_to_keep"] == 3
            logits = torch.zeros((1, 3, 5))
            logits[0, 0, 1] = 2.0
            logits[0, 1, 2] = 2.0
            return SimpleNamespace(logits=logits)

    value = _fluency_score(FakeModel(), FakeTokenizer(), make_point("f", "C", 1), "xy", torch)
    expected = 2.0 - math.log(math.exp(2.0) + 4.0)
    assert value == pytest.approx(expected)


def test_generated_token_trim_removes_batch_padding_after_eos() -> None:
    actual_ids, text_ids, ended_with_eos = _trim_generated_tokens([7, 8, 99, 99, 99], {99})
    assert actual_ids == [7, 8, 99]
    assert text_ids == [7, 8]
    assert ended_with_eos is True
    assert _trim_generated_tokens([7, 8], {99}) == ([7, 8], [7, 8], False)


def test_fluency_scores_exact_generated_token_ids_including_eos() -> None:
    class FakeTokenizer:
        class Encoding(dict):
            @property
            def input_ids(self):
                return self["input_ids"]

        def apply_chat_template(self, messages, **kwargs):
            return "P"

        def __call__(self, text, **kwargs):
            assert text == "P"
            return self.Encoding(
                {
                    "input_ids": torch.tensor([[0]]),
                    "attention_mask": torch.ones((1, 1), dtype=torch.long),
                }
            )

    class FakeModel:
        def __init__(self):
            self.parameter = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self.parameter])

        def __call__(self, input_ids, **kwargs):
            assert input_ids.tolist() == [[0, 1, 2]]
            assert kwargs["logits_to_keep"] == 3
            logits = torch.zeros((1, 3, 5))
            logits[0, 0, 1] = 2.0
            logits[0, 1, 2] = 2.0
            return SimpleNamespace(logits=logits)

    value = _fluency_score_from_token_ids(FakeModel(), FakeTokenizer(), make_point("f", "C", 1), [1, 2], torch)
    expected = 2.0 - math.log(math.exp(2.0) + 4.0)
    assert value == pytest.approx(expected)


def test_runtime_gate_requires_gpu1_sdpa_seed_and_single_device() -> None:
    valid = {
        "attention": "sdpa",
        "enable_thinking": False,
        "seed": 20261126,
        "cuda_visible_devices": s12_c_guard.GPU1_UUID,
        "visible_cuda_device_count": 1,
        "tensor_parallel_size": 1,
        "max_model_len": 40_960,
    }
    assert _runtime_blockers(valid) == []
    assert _runtime_blockers({**valid, "attention": "flash_attention"})
    assert _runtime_blockers(
        {
            **valid,
            "judge": "mistral24b",
            "max_output_tokens": 64,
            "tokenizer_mode": "transformers",
        },
        judge="mistral24b",
    )


def test_private_outputs_use_restrictive_modes(tmp_path) -> None:
    json_path = tmp_path / "private" / "report.json"
    jsonl_path = tmp_path / "private" / "raw.jsonl"
    write_private_json(json_path, {"aggregate": 1})
    append_private_jsonl(jsonl_path, [{"task_id": "private-1", "reply": "sensitive"}])
    assert stat.S_IMODE(json_path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(json_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(jsonl_path.stat().st_mode) == 0o600


def test_gpu_guard_stops_on_any_gpu0_snapshot_change() -> None:
    baseline = (100_000, ("123, vllm, 99000 MiB",))
    assert not gpu0_changed(baseline, baseline)
    assert gpu0_changed(baseline, (100_001, baseline[1]))
    assert gpu0_changed(baseline, (100_000, ("123, vllm, 99000 MiB", "456, python, 1 MiB")))


def test_gpu_status_filters_global_process_query_by_uuid(monkeypatch) -> None:
    rows = "\n".join(
        [
            f"{s12_c_guard.GPU0_UUID}, 1, protected-vllm, 100000",
            f"{s12_c_guard.GPU1_UUID}, 2, allowed-job, 25000",
            "GPU-forbidden, 3, unrelated, 50000",
        ]
    )

    def query(arguments):
        if "--query-gpu=memory.used" in arguments:
            return "25"
        return rows

    monkeypatch.setattr(s12_c_guard, "_nvidia_smi", query)
    assert s12_c_guard._gpu_status(s12_c_guard.GPU1_UUID) == (
        25,
        (f"{s12_c_guard.GPU1_UUID}, 2, allowed-job, 25000",),
    )


def test_gpu_guard_terminates_child_when_gpu0_changes(tmp_path, monkeypatch, capsys) -> None:
    baseline = (100_000, ("123, vllm, 99000 MiB",))
    changed = (100_001, baseline[1])
    gpu0_calls = 0

    def gpu_status(uuid: str):
        nonlocal gpu0_calls
        if uuid == s12_c_guard.GPU0_UUID:
            gpu0_calls += 1
            return baseline if gpu0_calls == 1 else changed
        return 0, ()

    class FakeProcess:
        pid = 4321

        def __init__(self):
            self.returncode = None
            self.terminated = False

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if timeout is not None and not self.terminated:
                raise subprocess.TimeoutExpired("fake", timeout)
            self.returncode = -15 if self.terminated else 0
            return self.returncode

    process = FakeProcess()
    killed = []

    def killpg(pid, signal):
        killed.append((pid, signal))
        process.terminated = True

    monkeypatch.setattr(s12_c_guard, "_gpu_status", gpu_status)
    monkeypatch.setattr(s12_c_guard.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(s12_c_guard.os, "killpg", killpg)
    monkeypatch.setattr(
        "sys.argv",
        ["s12_c_guard.py", "--log", str(tmp_path / "guard.log"), "--", "python", "-c", "pass"],
    )
    old_umask = s12_c_guard.os.umask(0)
    s12_c_guard.os.umask(old_umask)
    try:
        result = s12_c_guard.main()
    finally:
        s12_c_guard.os.umask(old_umask)
    assert result == 86
    assert killed == [(4321, s12_c_guard.signal.SIGTERM)]
    assert "GPU0 status changed" in capsys.readouterr().out
