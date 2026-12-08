"""Structure forced during generation, so no output needs repairing afterwards.

v4 asks the model for flat JSON objects of enum values (the scene gate, each
object's class and attributes). EnumTemplate writes the braces, keys and quotes
itself and lets the model choose only among a field's values, so the model cannot
skip, rename or add a field, write a value outside its enum, or run on forever:
grammar-constrained decoding for this one format, without a grammar library in the
pinned runtime. jump_forward feeds the forced tokens in one forward each.
"""


class EnumTemplate:
    """Logits processor forcing a flat JSON object whose values come from fixed enums.

    `{"field1": "value1", "field2": "value2"}` then a stop token. The template writes
    the braces, keys and quotes itself; at each value the model may only take tokens
    that continue one of the field's values, through a token trie, and a value ends
    with the closing quote, so it is always exactly one of them. `next_field(chosen)`
    gives the next (name, values) from the values chosen so far, or None to close the
    object: the attributes asked can follow the class the model picked, and a
    "background" answer can end the object at once.

    Keys and values are encoded on their own, not as BPE would merge the whole line;
    the model reads a valid JSON string either way.
    """

    def __init__(self, tokenizer, prefix_length, next_field, stop_ids):
        self.tokenizer, self.prefix_length = tokenizer, prefix_length
        self.next_field, self.stop_ids = next_field, list(stop_ids)
        self.quote = self.encode('"')
        if len(self.quote) != 1:
            raise ValueError("EnumTemplate needs a single-token quote")
        self.tries, self.literals = {}, {}

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def literal(self, text):
        if text not in self.literals:
            self.literals[text] = self.encode(text)
        return self.literals[text]

    def trie(self, values):
        """{token: child} nodes; a value's path ends with the quote token at None."""
        key = tuple(values)
        if key not in self.tries:
            root = {}
            for value in values:
                node = root
                for token in [*self.encode(value), *self.quote]:
                    node = node.setdefault(token, {})
                node[None] = value
            self.tries[key] = root
        return self.tries[key]

    def walk(self, generated):
        """(chosen {field: value}, action, allowed tokens, field being chosen).

        action is "force" (one allowed token), "choose" (several), or "done" when the
        object and its stop token are complete.
        """
        chosen, position, first = {}, 0, True
        while True:
            field = self.next_field(dict(chosen))
            if field is None:
                pieces = [*self.literal("}"), self.stop_ids[0]]
                for token in pieces:
                    if position == len(generated):
                        return chosen, "force", [token], None
                    position += 1
                return chosen, "done", [], None
            name, values = field
            opening = ('{"' if first else ', "') + name + '": "'
            first = False
            for token in self.literal(opening):
                if position == len(generated):
                    return chosen, "force", [token], name
                position += 1
            node = self.trie(values)
            while None not in node:
                if position == len(generated):
                    allowed = list(node)
                    action = "force" if len(allowed) == 1 else "choose"
                    return chosen, action, allowed, name
                node = node.get(generated[position])
                if node is None:
                    raise ValueError("Generated tokens left the EnumTemplate")
                position += 1
            chosen[name] = node[None]

    @property
    def budget(self):
        """An upper bound on the tokens any answer takes, for max_new_tokens."""
        return 512

    def __call__(self, input_ids, scores):
        _, action, allowed, _ = self.walk(input_ids[0, self.prefix_length :].tolist())
        keep = scores[:, allowed].clone() if allowed else None
        scores.fill_(float("-inf"))
        if action == "force":
            scores[:, allowed[0]] = 0
        elif action == "choose":
            scores[:, allowed] = keep
        else:
            scores[:, self.stop_ids[0]] = 0
        return scores

    def read(self, tokens, step_scores=None):
        """{field: {"value", "p"}} from the generated tokens.

        With `step_scores` (the processed logits of each step), p is the product, over
        the steps where the model had a choice within the field, of the chosen token's
        probability among the allowed ones: the model's confidence in that value.
        """
        import math

        result, position = {}, 0
        tokens = list(tokens)
        while position <= len(tokens):
            chosen, action, allowed, name = self.walk(tokens[:position])
            if action == "done" or position == len(tokens):
                for field, value in chosen.items():
                    result.setdefault(field, {"value": value, "p": 1.0})["value"] = value
                return result
            if action == "choose" and step_scores is not None and name is not None:
                row = step_scores[position].float()
                logits = row[allowed]
                probs = (logits - logits.max()).exp()
                p = float(probs[allowed.index(tokens[position])] / probs.sum())
                entry = result.setdefault(name, {"value": None, "p": 1.0})
                entry["p"] = math.prod((entry["p"], p))
            position += 1
        return result


def jump_forward(model, inputs, template, max_forwards=256):
    """Greedy decoding of an EnumTemplate answer, forced tokens fed in runs.

    Generating token by token spends one forward per key, quote and brace although the
    template already knows them; on a GPU where each forward is launch-bound (Qwen3.5's
    Gated DeltaNet on the PyTorch path: ~60 ms per token on a V100) that is most of the
    time. Here each forward takes the chosen value token together with every forced
    token after it, so a forward happens once per choice (jump-forward decoding, as in
    SGLang's compressed FSM). Greedy among the allowed tokens, as the HF path with
    EnumTemplate would be.

    `inputs` are the prompt's model inputs. Returns (tokens, fields, forwards):
    fields is {field: {"value", "p"}} as EnumTemplate.read gives.
    """
    import torch

    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "rope_deltas"):
        inner.rope_deltas = None
    with torch.inference_mode():
        out = model(**inputs, use_cache=True, logits_to_keep=1)
        cache, logits = out.past_key_values, out.logits[0, -1]
        device = logits.device
        generated, confidence, forwards = [], {}, 1
        while True:
            _, action, allowed, name = template.walk(generated)
            run = []
            if action == "done":
                break
            if action == "choose":
                scores = logits[allowed].float()
                probs = torch.softmax(scores, dim=-1)
                best = int(probs.argmax())
                run.append(allowed[best])
                confidence[name] = confidence.get(name, 1.0) * float(probs[best])
            while True:
                _, after, forced, _ = template.walk(generated + run)
                if after != "force":
                    break
                run.append(forced[0])
            generated += run
            if after == "done":
                break
            if forwards >= max_forwards:
                raise ValueError("EnumTemplate answer exceeded its forward budget")
            out = model(
                input_ids=torch.tensor([run], device=device),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache, logits = out.past_key_values, out.logits[0, -1]
            forwards += 1
    chosen, _, _, _ = template.walk(generated)
    fields = {k: {"value": v, "p": confidence.get(k, 1.0)} for k, v in chosen.items()}
    return generated, fields, forwards
