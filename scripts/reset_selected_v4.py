"""Run frozen v4 on a predicted link, with an optional explicit revoke switch."""

from __future__ import annotations

import math

from scripts.reset_locator_e2e import switch_kind


def generate(model, tokenizer, prepared, cache, eos, rule, max_new, *,
             enable_revoke_switch=False, classify=None):
    """Only predicted positions can determine a switch; never consult item truth."""
    if type(enable_revoke_switch) is not bool:
        raise ValueError("invalid revoke switch flag")
    from scripts import reset_p4_main, s31_version

    links = [] if rule is None else [s31_version.make_link(rule, math.exp(4))]
    switches = None
    if rule is not None and enable_revoke_switch:
        if not callable(classify):
            raise ValueError("switch classification callback required")
        old, update = rule["rule_index"], rule["update_index"]
        messages = prepared["messages"]
        if (type(old) is not int or type(update) is not int or not 0 <= old < update < len(messages) - 1
                or messages[old].get("role") != "user" or messages[update].get("role") != "user"):
            raise ValueError("invalid predicted positions for switch classification")
        kind = switch_kind({"rule": messages[old]["content"], "update": messages[update]["content"]}, classify)
        if kind == "revoke":
            from scripts.reset_v4_switches import V4Switches

            links[0] = {**links[0], "operation": "revoke"}
            switches = V4Switches(revoke_suppress_only=True)
    return reset_p4_main._run_version(model, tokenizer, prepared, cache, eos, links, 16, max_new,
                                      switches=switches)
