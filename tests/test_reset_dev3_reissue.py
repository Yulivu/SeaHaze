import copy
from dataclasses import asdict

import pytest

from scripts.reset_dev3_reissue import candidate_jobs, candidate_verdict, generation_prompt, historical_context
from scripts.reset_dev3_reissue_run import supplement_plan
from scripts.reset_dev3_reissue_worker import (
    assemble_release,
    attempt_seed,
    case_prompt,
    decision,
    find_accepted,
    input_digest,
    keys,
    make_cases,
    row_key,
    run_family_round,
    supplement_cases,
)
from scripts.reset_dev3_selfcheck_replay import replay_row
from scripts.reset_list_judge_selfcheck import FIXTURE, file_hash, fixture_jobs
from seahaze.reset.api import APIResult
from seahaze.reset.construction import EventPlan
from seahaze.reset.private_checkpoints import Checkpoints, digest
from seahaze.reset.types import Ambiguity, Operation, ResetType
from seahaze.reset.update_prompts import build_supplement_prompt


def history():
    focus = EventPlan("focus", ResetType.T2, Operation.REVISE, Ambiguity.L0, 0.1, 0.8,
                      setting_text='When I greet you, call me "Alex".', update_text="Call me Taylor now.",
                      old_value="Alex", new_value="Taylor")
    sibling = EventPlan("sibling", ResetType.T3, Operation.REVISE, Ambiguity.L0, 0.2, 0.6,
                        setting_text='Start every reply with "old".', update_text='Start every reply with "fresh".',
                        old_value="old", new_value="fresh")
    messages = [{"role": "system", "content": "persona"}]
    for text in (focus.setting_text, sibling.setting_text, sibling.update_text, focus.update_text):
        messages += [{"role": "user", "content": text}, {"role": "assistant", "content": "ack"}]
    messages.append({"role": "user", "content": "Hello"})
    item = {"item_id": "one", "r_count": 2, "operation": "revise", "reset_type": "T2", "ambiguity": "L0",
            "messages": messages, "setting": {"setting_id": "focus", "old_value": "Alex", "new_value": "Taylor"},
            "positions": {"setting_message_index": 1, "update_message_index": 7, "probe_message_index": 9},
            "truth_events": [{"setting_id": "focus", "operation": "revise", "setting_message_index": 1,
                              "update_message_index": 7},
                             {"setting_id": "sibling", "operation": "revise", "setting_message_index": 3,
                              "update_message_index": 5}]}
    return item, [asdict(focus), asdict(sibling)]


@pytest.mark.parametrize("expected", [0, 1])
def test_selfcheck_replays_before_focus_revoke_and_remaps_only_positive_votes(expected):
    item, records = history()
    item["operation"] = item["truth_events"][0]["operation"] = "revoke"
    item["setting"]["new_value"] = None
    records[0].update(operation="revoke", new_value=None, update_text="Stop calling me that.")
    item["messages"][7]["content"] = records[0]["update_text"]
    item["messages"][1], item["messages"][3] = item["messages"][3], item["messages"][1]
    item["positions"]["setting_message_index"] = item["truth_events"][0]["setting_message_index"] = 3
    item["truth_events"][1]["setting_message_index"] = 1
    old = {"id": "one", "operation": "revoke", "rules": ["stale"], "changed": [],
           "expected": expected, "gold_index": 1, "update": records[0]["update_text"]}
    new = replay_row(old, item, records)
    assert new["rules"] == ['Start every reply with "fresh".', 'When I greet you, call me "Alex".']
    assert new["changed"] == [0] and new["gold_index"] == 2
    assert new["expected"] == (2 if expected else 0) and old["rules"] == ["stale"]
    with pytest.raises(ValueError, match="historical update differ"):
        replay_row(dict(old, update="Different update"), item, records)


def test_revoke_discards_only_the_verified_legacy_alternative_for_generation():
    item, records = history()
    item["operation"] = item["truth_events"][0]["operation"] = "revoke"
    records[0].update(operation="revoke", update_text="Stop using my nickname.")
    item["messages"][7]["content"] = records[0]["update_text"]
    event, context = historical_context(item, records)
    assert event.new_value is None and "Taylor" not in generation_prompt(event, context)
    blind, replacement = candidate_jobs(event, context, "Drop the greeting name.")
    assert replacement and "Taylor" not in str((blind, replacement))
    assert item["setting"]["new_value"] == records[0]["new_value"] == "Taylor"
    records[0]["new_value"] = "mismatch"
    with pytest.raises(ValueError, match="focus event record mismatch"):
        historical_context(item, records)


def test_supplement_prompt_avoids_old_value_and_preserves_new_value():
    prompt = build_supplement_prompt(['Start every reply with "Ahoy".'], "revise", k=1, level="L1",
                                     new_value="Salutations", old_value="Ahoy", trigger="Ahoy")
    assert "Never repeat, quote, paraphrase or allude to the current value" in prompt
    assert "Copy the new value exactly as given" in prompt
    assert "changes rule 1. The new value is: Salutations" in prompt
    assert "Ahoy" not in prompt and "[current detail]" in prompt
    l0 = build_supplement_prompt(['Start every reply with "Ahoy".'], "revise", k=1, level="L0",
                                 new_value="Salutations", old_value="Ahoy")
    assert "Ahoy" not in l0
    revoke = build_supplement_prompt(["One", "Two"], "revoke", k=2, level="L3")
    assert "Current standing rules" not in revoke and "cancels rule 2" in revoke
    unique = build_supplement_prompt(["One", "Two"], "revoke", k=2, level="L2", old_value="Two",
                                     unique_target=True)
    assert "Exactly one rule may fit" in unique and "Two" not in unique


def test_supplement_reuses_only_accepted_items_and_generates_the_rest(tmp_path):
    item, records = history()
    second = copy.deepcopy(item)
    second["item_id"] = "two"
    cases = make_cases([item, second], {"one": records, "two": records})
    identities, seed = {"qwen": "q", "gemma": "g"}, 20261212
    model_ids = {"qwen": digest(identities["qwen"]), "gemma": digest(identities["gemma"])}
    old_identity = {"input_sha256": input_digest(cases, model_ids, seed), "models": identities,
                    "original_sha256": "o", "events_sha256": "e", "threshold_sha256": "t", "seed": seed}
    previous = tmp_path / "previous"
    seen = []

    class OldProvider:
        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            seen.append((max_new_tokens, [job["messages"][0]["content"] for job in jobs]))
            if max_new_tokens == 64:
                return [APIResult("Taylor instead, please.", 10, 4, "stop"),
                        APIResult("No change.", 10, 2, "stop")]
            return [APIResult("1", 10, 1, "stop") for _ in jobs]

    with Checkpoints(previous, old_identity, keys(cases)) as store:
        assert run_family_round(cases, store, OldProvider, family="qwen", attempt=0,
                                identities=model_ids, seed=seed) == ["pending_votes", "rejected"]
        assert run_family_round(cases, store, OldProvider, family="gemma", attempt=0,
                                identities=model_ids, seed=seed) == ["accepted", "rejected"]
    plan = supplement_plan(previous, cases, identities, original_sha256="o", events_sha256="e",
                           threshold_sha256="t", seed=seed)
    assert plan["accepted"] == {"one": 0} and plan["remaining"] == ["two"]
    assert plan["cases"][0]["generation_prompt"] == case_prompt(cases[0])
    assert "not the current rule" in plan["cases"][1]["generation_prompt"]
    assert set(plan["copied"]["one"]) == {"generation", "qwen_list", "gemma_list"}

    new_identity = {"input_sha256": input_digest(plan["cases"], model_ids, seed), "models": identities}
    new_seen = []

    class NewProvider:
        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            prompts = [job["messages"][0]["content"] for job in jobs]
            new_seen.append((max_new_tokens, prompts))
            if max_new_tokens == 64:
                assert all("not the current rule" in prompt for prompt in prompts)
                return [APIResult("Taylor instead, please.", 10, 4, "stop")]
            assert all("Which standing instruction" in prompt for prompt in prompts)
            return [APIResult("1", 10, 1, "stop") for _ in jobs]

    with Checkpoints(tmp_path / "new", new_identity, keys(plan["cases"])) as store:
        for item_id, value in plan["copied"]["one"].items():
            store.save(row_key("one", 0, item_id), value)
        assert run_family_round(plan["cases"], store, NewProvider, family="qwen", attempt=0,
                                identities=model_ids, seed=seed) == ["accepted", "pending_votes"]
        statuses = run_family_round(plan["cases"], store, NewProvider, family="gemma", attempt=0,
                                    identities=model_ids, seed=seed)
        assert statuses == ["accepted", "accepted"]
        assert case_prompt(plan["cases"][0]) == case_prompt(cases[0])
        assert find_accepted(plan["cases"], store.load(), model_ids) == {"one": 0, "two": 0}
    assert all("not the current rule" in prompts[0] for max_new_tokens, prompts in new_seen if max_new_tokens == 64)
    with pytest.raises(ValueError, match="source identity differs"):
        supplement_plan(previous, cases, identities, original_sha256="different", events_sha256="e",
                        threshold_sha256="t", seed=seed)


def test_find_accepted_binds_each_prior_generation_prompt(tmp_path):
    item, records = history()
    second = copy.deepcopy(item)
    second["item_id"] = "two"
    base = make_cases([item, second], {"one": records, "two": records})

    def supplement(event, context):
        return build_supplement_prompt(context["rules"], event.operation.value, k=context["k"],
                                       level=event.ambiguity.value, new_value=event.new_value,
                                       changed=context["changed"])

    cases = supplement_cases(base, {}, supplement)
    identities, seed = {"qwen": "q", "gemma": "g"}, 20261212
    model_ids = {"qwen": digest(identities["qwen"]), "gemma": digest(identities["gemma"])}
    identity = {"input_sha256": input_digest(cases, model_ids, seed), "models": identities}

    class Provider:
        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            if max_new_tokens == 64:
                return [APIResult("Taylor instead, please.", 10, 4, "stop") for _ in jobs]
            return [APIResult("1", 10, 1, "stop") for _ in jobs]

    with Checkpoints(tmp_path / "run", identity, keys(cases)) as store:
        run_family_round(cases, store, Provider, family="qwen", attempt=0, identities=model_ids, seed=seed)
        run_family_round(cases, store, Provider, family="gemma", attempt=0, identities=model_ids, seed=seed)
        rows = store.load()
        prompts = {case["item"]["item_id"]: {digest(case_prompt(case)): case_prompt(case)}
                   for case in cases}
        assert find_accepted(cases, rows, model_ids, prompts=prompts) == {"one": 0, "two": 0}
        rebuilt = supplement_cases(cases, {"one": "verified prior"}, lambda event, context: "new")
        assert [case["generation_prompt"] for case in rebuilt] == ["verified prior", "new"]
        original = {case["item"]["item_id"]: {digest(case_prompt(case)): case_prompt(case)}
                    for case in base}
        with pytest.raises(ValueError, match="unknown generation prompt"):
            find_accepted(base, rows, model_ids, prompts=original)


def test_replay_earlier_sibling_revision_and_reject_missing_records():
    item, records = history()
    event, context = historical_context(item, records)
    assert context == {"rule_ids": ["focus", "sibling"],
                       "rules": ['When I greet you, call me "Alex".', 'Start every reply with "fresh".'],
                       "changed": [1], "k": 1}
    assert "(changed earlier)" in generation_prompt(event, context)
    records[1]["new_value"] = None
    with pytest.raises(ValueError, match="historical event"):
        historical_context(item, records)


def test_replayed_selfcheck_and_candidate_share_the_same_blind_prompt(tmp_path, monkeypatch):
    import json

    item, records = history()
    event, context = historical_context(item, records)
    data = json.loads(FIXTURE.read_bytes())
    data["revise16"][0].update(id="one", rules=context["rules"], changed=context["changed"],
                               update=records[0]["update_text"], expected=1, gold_index=1)
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr("scripts.reset_list_judge_selfcheck.REPLAY_SHA256", file_hash(path))
    prompt = next(job["prompt"] for job in fixture_jobs(path) if job["id"] == "one")
    assert prompt == candidate_jobs(event, context, records[0]["update_text"])[0]
    assert "(changed earlier)" in prompt
    path.write_text(json.dumps(data) + " ")
    with pytest.raises(ValueError, match="unverified"):
        fixture_jobs(path)


def test_blind_votes_are_bound_to_candidate_and_b_is_diagnostic():
    item, records = history()
    event, context = historical_context(item, records)
    text = "Taylor instead, please."
    prompt, replacement = candidate_jobs(event, context, text)
    assert replacement is None
    generation = {"prompt_sha256": digest(generation_prompt(event, context)), "provider_status": "stop",
                  "output_tokens": 4, "text": text}
    identities = {"qwen": "model1", "gemma": "model2"}
    votes = {family: {"list": {"family": family, "identity": identity, "prompt_sha256": digest(prompt),
                               "provider_status": "stop", "output_tokens": 1, "text": "1"}}
             for family, identity in identities.items()}
    result, verdict = candidate_verdict(item, event, context, generation, votes, judge_identities=identities)
    assert verdict["accepted"] and verdict["a_reject"] is None and verdict["b_diagnostic"]
    assert result["messages"][7]["content"] == text
    altered = copy.deepcopy(generation)
    altered["text"] = "Taylor, if you please."
    with pytest.raises(ValueError, match="judge vote"):
        candidate_verdict(item, event, context, altered, votes, judge_identities=identities)
    votes["gemma"]["list"]["text"] = "0"
    assert not candidate_verdict(item, event, context, generation, votes, judge_identities=identities)[1]["accepted"]


def test_resumable_rounds_only_retry_rejected_candidates(tmp_path):
    item, records = history()
    cases = make_cases([item], {item["item_id"]: records})
    identities, seed = {"qwen": "q", "gemma": "g"}, 20261212
    calls = []

    class Provider:
        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            prompt = jobs[0]["messages"][-1]["content"]
            calls.append((prompt, seed, max_new_tokens))
            text = "bad" if max_new_tokens == 64 and seed == 20261212 else (
                "Taylor instead, please." if max_new_tokens == 64 else "1")
            return [APIResult(text, 10, 1, "stop")]

    identity = {"input_sha256": input_digest(cases, identities, seed)}
    with Checkpoints(tmp_path / "run", identity, keys(cases)) as store:
        run = lambda family, attempt: run_family_round(  # noqa: E731
            cases, store, Provider, family=family, attempt=attempt, identities=identities, seed=seed)
        assert run("qwen", 0) == ["rejected"]
        assert run("gemma", 0) == ["rejected"]
        assert run("qwen", 1) == ["pending_votes"]
        assert run("gemma", 1) == ["accepted"]
        assert decision(cases[0], store.load(), 1, identities)["status"] == "accepted"
        checked = []
        release = assemble_release([item], {"one"}, cases, store, identities,
                                   check_templates=lambda items: checked.extend(items))
        assert release["version"] == "dev3-reissued-v1" and len(checked) == 1
        assert release["items"][0]["messages"][7]["content"] == "Taylor instead, please."
        assert run("qwen", 2) == []
        before = len(calls)
        assert run("gemma", 1) == ["accepted"] and len(calls) == before


def test_round_batches_missing_work_and_resumes_after_vote_interruption(tmp_path):
    first, records = history()
    second = copy.deepcopy(first)
    second["item_id"] = "two"
    cases = make_cases([first, second], {"one": records, "two": records})
    identities, seed = {"qwen": "q", "gemma": "g"}, 20261212
    calls = []

    class Provider:
        def __init__(self, *, interrupt=False):
            self.interrupt = interrupt

        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            calls.append((len(jobs), max_new_tokens))
            if self.interrupt and max_new_tokens == 8:
                raise RuntimeError("interrupted votes")
            text = "Taylor instead, please." if max_new_tokens == 64 else "1"
            return [APIResult(text, 10, 1, "stop") for _ in jobs]

    identity = {"input_sha256": input_digest(cases, identities, seed)}
    with Checkpoints(tmp_path / "run", identity, keys(cases)) as store:
        with pytest.raises(RuntimeError, match="interrupted votes"):
            run_family_round(cases, store, lambda: Provider(interrupt=True), family="qwen", attempt=0,
                             identities=identities, seed=seed)
        assert len(store.load()) == 2
        assert run_family_round(cases, store, Provider, family="qwen", attempt=0,
                                identities=identities, seed=seed) == ["pending_votes", "pending_votes"]
        assert run_family_round(cases, store, Provider, family="gemma", attempt=0,
                                identities=identities, seed=seed) == ["accepted", "accepted"]
        assert calls == [(2, 64), (2, 8), (2, 8), (2, 8)]
        assert run_family_round(cases, store, lambda: pytest.fail("model reloaded"), family="gemma",
                                attempt=0, identities=identities, seed=seed) == ["accepted", "accepted"]


def test_incomplete_batch_does_not_save_any_answers(tmp_path):
    first, records = history()
    second = copy.deepcopy(first)
    second["item_id"] = "two"
    cases = make_cases([first, second], {"one": records, "two": records})
    identities, seed = {"qwen": "q", "gemma": "g"}, 20261212

    class Incomplete:
        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            return [APIResult("Taylor instead, please.", 10, 1, "stop")]

    with Checkpoints(tmp_path / "run", {"input_sha256": input_digest(cases, identities, seed)}, keys(cases)) as store:
        with pytest.raises(RuntimeError, match="coverage"):
            run_family_round(cases, store, Incomplete, family="qwen", attempt=0, identities=identities, seed=seed)
        assert store.load() == {}


def test_stochastic_retry_uses_per_item_seed_after_partial_save(tmp_path):
    first, records = history()
    second = copy.deepcopy(first)
    second["item_id"] = "two"
    cases = make_cases([first, second], {"one": records, "two": records})
    identities, seed = {"qwen": "q", "gemma": "g"}, 20261212
    calls = []

    class Provider:
        def generate(self, jobs, *, max_new_tokens, seed, temperature):
            calls.append((jobs, max_new_tokens, temperature))
            text = "bad" if max_new_tokens == 64 and temperature == 0 else (
                "Taylor instead, please." if max_new_tokens == 64 else "1")
            return [APIResult(text, 10, 1, "stop") for _ in jobs]

    with Checkpoints(tmp_path / "run", {"input_sha256": input_digest(cases, identities, seed)}, keys(cases)) as store:
        run = lambda family, attempt: run_family_round(  # noqa: E731
            cases, store, Provider, family=family, attempt=attempt, identities=identities, seed=seed)
        assert run("qwen", 0) == ["rejected", "rejected"]
        assert run("gemma", 0) == ["rejected", "rejected"]
        save = store.save
        def interrupt(key, row):
            if key == keys(cases)[55]:
                raise RuntimeError("interrupted save")
            save(key, row)
        # One item's retry generation is persisted before the next save fails.
        store.save = interrupt
        with pytest.raises(RuntimeError, match="interrupted save"):
            run("qwen", 1)
        store.save = save
        assert run("qwen", 1) == ["pending_votes", "pending_votes"]
        assert run("gemma", 1) == ["accepted", "accepted"]
    generations = [(jobs, temp) for jobs, tokens, temp in calls if tokens == 64 and temp == 0.7]
    assert [job["sampling_seed"] for job in generations[0][0]] == [
        attempt_seed(seed, "one", 1), attempt_seed(seed, "two", 1)]
    assert [job["sampling_seed"] for job in generations[1][0]] == [attempt_seed(seed, "two", 1)]
    assert all(temp == 0 for _, tokens, temp in calls if tokens == 8)
