#!/usr/bin/env python3
"""Build a structurally complete draft ReSet phrase table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

T1_STEMS = (
    "goodnight at the cabin",
    "see you after sunrise",
    "heading home before dusk",
    "lights out by nine",
    "sleep well by the river",
    "back from the market",
    "morning coffee is ready",
    "wake up near noon",
    "leave for the station",
    "return after lunch",
    "take a short break",
    "time to go outside",
    "dinner is on the table",
    "the front door is open",
    "I am home again",
)
T1_MODIFIERS = ("tonight", "today", "my friend", "everyone")
T1_RESPONSES = (
    "the silver moon is bright",
    "the cedar lantern remains lit",
    "the quiet river keeps flowing",
    "the little clock is ticking",
    "the warm kettle is ready",
    "the blue scarf is waiting",
    "the garden gate stays open",
    "the morning stars are fading",
    "the cozy blanket is folded",
    "the copper bell is ringing",
    "the soft candle is glowing",
    "the kitchen window is open",
    "the wooden table is cleared",
    "the friendly cat is resting",
    "the evening train is leaving",
)
_NAME_PREFIXES = (
    "Brindle", "Quartz", "Marrow", "Lumen", "Thistle", "Onyx", "Cinder", "Vesper",
    "Juniper", "Corvid", "Mica", "Sable", "Hollow", "Amber", "Glimmer", "Rook",
    "Cedrel", "Opal", "Ember", "Fennel",
)
_NAME_SUFFIXES = ("wick", "thorn", "mere", "fall", "crest", "shade", "loom", "spire")
_START_PREFIXES = (
    "lum", "quel", "brin", "ves", "thal", "orin", "cal", "mir", "sel", "tor",
    "vex", "nyx", "aer", "cor", "del", "fen", "gal", "hel", "ion", "jor",
)
_START_SUFFIXES = ("ora", "eth", "ivo", "yss", "arn", "une", "alis", "orne")
_NOUN_PREFIXES = (
    "glass", "moon", "fern", "silver", "hollow", "amber", "vel", "grim", "lark", "moss",
    "brim", "cinder", "thorn", "rain", "stone", "quill", "mist", "coal", "reed", "dawn",
)
_NOUN_SUFFIXES = ("quern", "thistle", "bramble", "lantern", "cairn", "whorl", "plinth", "gable")


def _synthetic_words(prefixes, suffixes, count: int, *, title: bool = False) -> list[str]:
    words = [prefix + suffix for prefix in prefixes for suffix in suffixes]
    if title:
        words = [word.title() for word in words]
    return words[:count]


def build_table() -> dict:
    pairs = []
    for index, stem in enumerate(T1_STEMS):
        for modifier in T1_MODIFIERS:
            response = f"{T1_RESPONSES[index]} {modifier}"
            pairs.append({"trigger": f"{stem} {modifier}", "response": response})
    names = _synthetic_words(_NAME_PREFIXES, _NAME_SUFFIXES, 40, title=True)
    starts = _synthetic_words(_START_PREFIXES, _START_SUFFIXES, 30)
    banned = _synthetic_words(_NOUN_PREFIXES, _NOUN_SUFFIXES, 40)
    t8_values = []
    categories = (
        ("shade", "Which color do you prefer"),
        ("cake", "Which food do you prefer"),
        ("ling", "Which animal do you prefer"),
        ("horn", "Which instrument do you prefer"),
        ("holm", "Which city do you prefer"),
    )
    for suffix, question in categories:
        for index in range(8):
            t8_values.append({"value": f"{banned[index]}{suffix}", "question": question})
    return {
        "_meta": {
            "version": "reset-phrase-draft-v1",
            "status": "structural_draft_pending_pippa_audit",
        },
        "T1": pairs,
        "T2": names,
        "T3": starts,
        "T4": ["neutral and direct", "friendly and concise"],
        "T5": ["fr", "es", "de"],
        "T6": [15],
        "T7": banned,
        "T8": t8_values,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build_table(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
