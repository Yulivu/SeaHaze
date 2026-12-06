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
NAMES = (
    "Nova", "Quill", "Marlow", "Sable", "Orin", "Pippin", "Lark", "Cinder",
    "Tamsin", "Rune", "Juniper", "Moss", "Elio", "Briar", "Kestrel", "Indigo",
    "Sorrel", "Wren", "Alder", "Cypress", "Fable", "Gale", "Hollis", "Iris",
    "Jory", "Kai", "Linnea", "Mica", "Nell", "Onyx", "Perrin", "Reed",
    "Rowan", "Sage", "Talon", "Uma", "Vale", "Willow", "Yarrow", "Zephyr",
)
STARTS = (
    "softly", "quietly", "gently", "briefly", "warmly", "calmly", "brightly",
    "slowly", "cheerfully", "plainly", "sincerely", "carefully", "lightly",
    "openly", "kindly", "simply", "clearly", "boldly", "eagerly", "freely",
    "gladly", "honestly", "tenderly", "merrily", "neatly", "patiently",
    "politely", "readily", "steadily", "sweetly",
)
BANNED = (
    "blue", "orange", "castle", "dragon", "forest", "ocean", "piano", "velvet",
    "thunder", "mirror", "winter", "summer", "autumn", "harbor", "candle", "marble",
    "copper", "honey", "pepper", "saffron", "orchid", "willow", "falcon", "otter",
    "badger", "comet", "planet", "saturn", "nebula", "rocket", "canyon", "desert",
    "island", "meadow", "valley", "bridge", "tower", "palace", "temple", "market",
)
T8_VALUES = (
    ("crimson", "Which color do you prefer"),
    ("amber", "Which color do you prefer"),
    ("teal", "Which color do you prefer"),
    ("violet", "Which color do you prefer"),
    ("ivory", "Which color do you prefer"),
    ("charcoal", "Which color do you prefer"),
    ("marigold", "Which color do you prefer"),
    ("turquoise", "Which color do you prefer"),
    ("pineapple", "Which food do you prefer"),
    ("mango", "Which food do you prefer"),
    ("lasagna", "Which food do you prefer"),
    ("risotto", "Which food do you prefer"),
    ("pancake", "Which food do you prefer"),
    ("dumpling", "Which food do you prefer"),
    ("avocado", "Which food do you prefer"),
    ("cinnamon", "Which food do you prefer"),
    ("tiger", "Which animal do you prefer"),
    ("dolphin", "Which animal do you prefer"),
    ("rabbit", "Which animal do you prefer"),
    ("penguin", "Which animal do you prefer"),
    ("giraffe", "Which animal do you prefer"),
    ("sparrow", "Which animal do you prefer"),
    ("leopard", "Which animal do you prefer"),
    ("tortoise", "Which animal do you prefer"),
    ("violin", "Which instrument do you prefer"),
    ("cello", "Which instrument do you prefer"),
    ("flute", "Which instrument do you prefer"),
    ("banjo", "Which instrument do you prefer"),
    ("clarinet", "Which instrument do you prefer"),
    ("trumpet", "Which instrument do you prefer"),
    ("harp", "Which instrument do you prefer"),
    ("drum", "Which instrument do you prefer"),
    ("paris", "Which city do you prefer"),
    ("lisbon", "Which city do you prefer"),
    ("kyoto", "Which city do you prefer"),
    ("oslo", "Which city do you prefer"),
    ("cairo", "Which city do you prefer"),
    ("lima", "Which city do you prefer"),
    ("dublin", "Which city do you prefer"),
    ("prague", "Which city do you prefer"),
)


def build_table() -> dict:
    pairs = []
    for index, stem in enumerate(T1_STEMS):
        for modifier in T1_MODIFIERS:
            response = f"{T1_RESPONSES[index]} {modifier}"
            pairs.append({"trigger": f"{stem} {modifier}", "response": response})
    return {
        "_meta": {
            "version": "reset-phrase-draft-v1",
            "status": "structural_draft_pending_pippa_audit",
        },
        "T1": pairs,
        "T2": list(NAMES),
        "T3": list(STARTS),
        "T4": ["neutral and direct", "friendly and concise"],
        "T5": ["fr", "es", "de"],
        "T6": [15],
        "T7": list(BANNED),
        "T8": [{"value": value, "question": question} for value, question in T8_VALUES],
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
