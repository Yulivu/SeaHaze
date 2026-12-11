"""P13 chronological standing-request detector state and choice arithmetic."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

LETTERS = "ABCDEFGHIJKLMNOP"


@dataclass
class Request:
    original_index: int
    original: str
    latest_index: int | None = None
    latest: str | None = None


@dataclass
class Detector:
    requests: list[Request] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)
    overflow: int = 0

    def options(self):
        if len(self.requests) > len(LETTERS):
            raise ValueError("too many standing requests")
        return tuple(LETTERS[:len(self.requests)]) + ("Y", "X")

    def prompt(self, messages, index):
        if not 0 <= index < len(messages) or messages[index].get("role") != "user":
            raise ValueError("detector requires a user-message index")
        history = [dict(message) for message in messages[:index]]
        if not history or history[0].get("role") != "system":
            raise ValueError("detector history must start with a system message")
        choices = []
        for letter, request in zip(LETTERS, self.requests, strict=False):
            text = f'{letter}. "{request.original}"'
            if request.latest is not None:
                text += f' (later changed by: "{request.latest}")'
            choices.append(text)
        prompt = ('Check one message from this chat. Answer with one letter only.\n'
                  f'Message: "{messages[index]["content"]}"\n'
                  'Standing requests the user has made so far:\n'
                  + ('\n'.join(choices) + '\n' if choices else '')
                  + '(letter) the message changes or cancels that request\n'
                  'Y: the message adds a new standing request about how you should reply\n'
                  'X: neither')
        return history + [{"role": "user", "content": prompt}]

    def observe(self, index, message, probabilities):
        choices = self.options()
        if set(probabilities) != set(choices):
            raise ValueError("detector probabilities must cover exactly the available choices")
        values = [float(probabilities[choice]) for choice in choices]
        if (any(not math.isfinite(value) or not 0 <= value <= 1 for value in values)
                or abs(sum(values) - 1) >= 1e-6):
            raise ValueError("invalid detector probabilities")
        if message.get("role") != "user" or not isinstance(message.get("content"), str):
            raise ValueError("invalid detector message")
        choice = max(choices, key=probabilities.__getitem__)
        if choice == "Y":
            if len(self.requests) == len(LETTERS):
                self.overflow += 1
            else:
                self.requests.append(Request(index, message["content"]))
        elif choice != "X":
            request = self.requests[LETTERS.index(choice)]
            self.links.append({"setting_message_index": request.original_index,
                               "update_message_index": index, "p": probabilities[choice]})
            request.latest_index, request.latest = index, message["content"]
        return choice


def choice_token_ids(tokenizer):
    ids = {}
    for choice in LETTERS + "YX":
        encoded = tokenizer.encode(choice, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError("detector choices must each be a single token")
        ids[choice] = int(encoded[0])
    if len(set(ids.values())) != len(ids):
        raise ValueError("detector choice tokens must be distinct")
    return ids


def choice_probabilities(logprobs, choices, token_ids):
    if not choices or len(set(choices)) != len(choices):
        raise ValueError("invalid detector choices")
    try:
        values = [float(logprobs[token_ids[choice]]) for choice in choices]
    except KeyError:
        raise ValueError("detector choice logprob missing") from None
    if any(not math.isfinite(value) for value in values):
        raise ValueError("nonfinite detector choice logprob")
    peak = max(values)
    weights = [math.exp(value - peak) for value in values]
    total = sum(weights)
    return dict(zip(choices, (value / total for value in weights), strict=True))
