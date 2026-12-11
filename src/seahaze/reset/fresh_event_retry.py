"""Event-isolated retry state for fresh dev3 candidates.

The caller persists the state after every transition and runs the local models.
This module neither starts a worker nor declares a candidate accepted.
"""

from __future__ import annotations

import copy
import hashlib
import json

MAX_ATTEMPTS = 10


def new_state(*, source_id, events):
    if not isinstance(source_id, str) or not source_id or not isinstance(events, list) or not events:
        raise ValueError("retry state needs a source and events")
    states = {}
    for event in events:
        event_id, operation = event.get("setting_id"), event.get("operation")
        if (not isinstance(event_id, str) or not event_id or event_id in states
                or operation not in {"keep", "control", "revoke", "revise", "mention"}):
            raise ValueError("invalid retry event identity or operation")
        if operation in {"revoke", "revise", "mention"}:
            states[event_id] = {"operation": operation, "attempts": 0, "source_epoch": 0,
                                "result": None, "qwen": None, "gemma": None}
    return {"source_id": source_id, "source_epoch": 0, "events": states}


def restore_initial(*, source_id, events, results, qwen, gemma):
    """Preserve recorded results and votes, including successful siblings."""
    state = new_state(source_id=source_id, events=events)
    if set(results) != set(state["events"]):
        raise ValueError("initial event result coverage mismatch")
    if set(qwen) != set(gemma) or not set(qwen).issubset(results):
        raise ValueError("initial judge coverage mismatch")
    for event_id, entry in state["events"].items():
        result = results[event_id]
        if not isinstance(result, dict) or type(result.get("success")) is not bool:
            raise ValueError("invalid initial result")
        entry.update(attempts=1, result=copy.deepcopy(result))
        if event_id in qwen:
            for family, votes in (("qwen", qwen), ("gemma", gemma)):
                vote = votes[event_id]
                if vote is not None and type(vote) is not bool:
                    raise ValueError("invalid initial vote")
                entry[family] = vote if vote is not None else "invalid"
    return state


def attempt_seed(*, run_seed, source_epoch, event_id, attempt):
    if (not isinstance(run_seed, str) or not run_seed or type(source_epoch) is not int or source_epoch < 0
            or not isinstance(event_id, str) or not event_id or type(attempt) is not int
            or not 1 <= attempt <= MAX_ATTEMPTS):
        raise ValueError("invalid event attempt seed inputs")
    payload = json.dumps([run_seed, source_epoch, event_id, attempt], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def next_action(state):
    """Select only one unresolved event; completed events are never regenerated."""
    for event_id, entry in state["events"].items():
        result = entry["result"]
        desired = entry["operation"] != "mention"
        if isinstance(result, dict) and result.get("success") is True:
            if entry["qwen"] is desired and entry["gemma"] is desired:
                continue
            if entry["qwen"] is None:
                return {"action": "judge", "event_id": event_id, "family": "qwen"}
            if entry["gemma"] is None:
                return {"action": "judge", "event_id": event_id, "family": "gemma"}
        if entry["attempts"] >= MAX_ATTEMPTS:
            return {"action": "replace_source", "event_id": event_id}
        return {"action": "generate", "event_id": event_id, "attempt": entry["attempts"] + 1}
    return {"action": "complete"}


def record_generation(state, event_id, result):
    expected = next_action(state)
    if expected.get("action") != "generate" or expected.get("event_id") != event_id or not isinstance(result, dict):
        raise ValueError("generation transition is not pending")
    state = copy.deepcopy(state)
    entry = state["events"][event_id]
    entry.update(attempts=expected["attempt"], result=copy.deepcopy(result), qwen=None, gemma=None)
    return state


def record_vote(state, event_id, family, vote):
    expected = next_action(state)
    if (expected != {"action": "judge", "event_id": event_id, "family": family}
            or vote not in (True, False, None) or (vote is not None and type(vote) is not bool)):
        raise ValueError("judge transition is not pending")
    state = copy.deepcopy(state)
    # An unparseable vote is a failed judgment, not an absent vote.
    state["events"][event_id][family] = vote if vote is not None else "invalid"
    return state


def replace_source(state, event_id, source_id):
    if (next_action(state) != {"action": "replace_source", "event_id": event_id}
            or not isinstance(source_id, str) or not source_id or source_id == state["source_id"]):
        raise ValueError("source replacement transition is not pending")
    state = copy.deepcopy(state)
    state["source_epoch"] += 1
    state["source_id"] = source_id
    entry = state["events"][event_id]
    entry.update(attempts=0, source_epoch=state["source_epoch"], result=None, qwen=None, gemma=None)
    return state
