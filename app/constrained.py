"""Structure forced during generation, so no output needs repairing afterwards.

The staged profile (app/staged.py) asks no JSON of the model: labels, statuses and
interactions are chosen by scoring answer letters. The one structured answer left is
the person template (hair, top, bottom, ...). SlotTemplate writes every slot name
itself, in order, and lets the model write only the values, each ended by a newline
within `max_value_tokens`; after the last value it ends the turn. The model cannot
skip, reorder, rename or add a slot, or run on forever: grammar-constrained decoding
for this one format, without a grammar library in the pinned runtime.
"""

import re

EMPTY_VALUES = re.compile(
    r"^(?:-+|không(?: thấy| rõ| có| nhìn thấy| xác định)?|chưa rõ|n/?a|none)$", re.I
)


class SlotTemplate:
    """Logits processor forcing "Name1: value\\nName2: value\\n..." then a stop token."""

    def __init__(self, tokenizer, prefix_length, slots, stop_ids, max_value_tokens=16):
        self.tokenizer, self.prefix_length = tokenizer, prefix_length
        self.prefixes = [tokenizer.encode(f"{name}:", add_special_tokens=False) for name in slots]
        newline = tokenizer.encode("\n", add_special_tokens=False)
        if len(newline) != 1:
            raise ValueError("SlotTemplate needs a single-token newline")
        self.newline, self.stop_ids = newline[0], list(stop_ids)
        self.max_value_tokens = max_value_tokens
        self.texts = {}

    @property
    def budget(self):
        """Tokens the longest answer takes: every slot name, value and newline, the stop."""
        return (
            sum(len(p) for p in self.prefixes)
            + len(self.prefixes) * (self.max_value_tokens + 1)
            + 1
        )

    def text(self, token):
        if token not in self.texts:
            self.texts[token] = self.tokenizer.decode([token])
        return self.texts[token]

    def next_step(self, generated):
        """("force", id) | ("free", None) for the token after `generated`."""
        position = 0
        for prefix in self.prefixes:
            written = len(generated) - position
            if written < len(prefix):
                return "force", prefix[written]
            position += len(prefix)
            count = 0
            while position < len(generated):
                token = generated[position]
                position += 1
                count += 1
                if "\n" in self.text(token):
                    break
            else:
                return ("force", self.newline) if count >= self.max_value_tokens else ("free", None)
        return "force", self.stop_ids[0]

    def __call__(self, input_ids, scores):
        action, token = self.next_step(input_ids[0, self.prefix_length :].tolist())
        if action == "force":
            scores.fill_(float("-inf"))
            scores[:, token] = 0
        else:
            # A value ends with a newline, never with the end of the turn.
            scores[:, self.stop_ids] = float("-inf")
        return scores


def parse_slots(text, slots):
    """{slot: value or None} from SlotTemplate output; "không thấy" and the like are None."""
    values = dict.fromkeys(slots)
    names = "|".join(re.escape(name) for name in slots)
    for line in (text or "").splitlines():
        match = re.match(rf"^\s*({names})\s*:\s*(.*)$", line)
        if not match:
            continue
        value = match.group(2).strip().strip(".;,").strip()
        if value and not EMPTY_VALUES.match(value):
            values[match.group(1)] = value
    return values
