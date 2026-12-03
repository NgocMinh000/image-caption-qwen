"""Model substitutes shared by pipeline tests."""

import re


class StagedBackend:
    """Answers the staged profile's questions from a script, like a model would.

    letter_probabilities reads the option lines of the question ("A. ba lô") and gives
    most of the mass to the first preferred text it finds (`prefer`, in order), with
    an optional bias toward the first letter; write returns scripted text chosen by
    the prompt. Every call is kept in `calls`.
    """

    def __init__(self, prefer=(), texts=None, first_letter_bias=0.0):
        self.prefer, self.texts = list(prefer), dict(texts or {})
        self.bias, self.calls = first_letter_bias, []
        self.manifest = {"checkpoint": {"repo_id": "fixture"}}

    def letter_probabilities(self, content, letters, system):
        question = content[-1]
        options = dict(re.findall(r"^([A-H])\. (.+)$", question, re.M))
        assert list(options) == list(letters)
        scores = dict.fromkeys(letters, 1.0)
        for wanted in self.prefer:
            hit = next((x for x, text in options.items() if text == wanted), None)
            if hit:
                scores[hit] = 20.0
                break
        scores[letters[0]] += self.bias
        total = sum(scores.values())
        self.calls.append(("choose", question))
        return {"probs": [scores[x] / total for x in letters], "mass": 0.9, "prompt_tokens": 10}

    def write(self, content, system, max_new_tokens, answer_prefix="", template=None, config=None):
        prompt = content[-1]
        self.calls.append(("write", prompt))
        if template:
            text = self.texts.get("person", "")
        else:
            key = next((k for k in self.texts if k != "person" and k in prompt), None)
            text = self.texts.get(key, "")
        return {"text": answer_prefix + text, "tokens": 5, "stop": "end_of_turn"}


class EchoDetector:
    def __init__(self, root, grounding="dino"):
        pass

    def load(self):
        pass

    def close(self):
        pass

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        on_forward("started")
        on_forward("completed")
        if group != "person" or source != "dino":
            return {"boxes": [], "scores": [], "text_labels": []}
        return {"boxes": [[0, 0, 32, 32]], "scores": [0.9], "text_labels": ["person"]}


class ParityCaption:
    def __init__(self, manifest=None, fail=False):
        self.manifest = manifest or {"checkpoint": {"repo_id": "fixture"}}
        self.fail = fail
        self.parity_calls = 0
        self.parity_verified = False

    def verify_native_parity(self, image):
        self.parity_calls += 1
        if self.fail:
            raise ValueError("Native processor assembly parity failed: input_ids")
        self.parity_verified = True
        return {"native_inputs_equal": True, "argmax_equal": True}

    def caption_crops(self, image, rows, attempt, config, on_event=None):
        self.crop_calls = getattr(self, "crop_calls", 0) + 1
        return self.answer(rows)

    def caption(self, image, rows, attempt):
        assert self.parity_verified
        return self.answer(rows)

    def answer(self, rows):
        return {
            "caption": "Người.",
            "relations": [],
            "objects": [
                {
                    "id": r["id"],
                    "name_vi": "Người",
                    "description_vi": "Người.",
                    "status": "confirmed",
                    "duplicate_of": None,
                }
                for r in rows
            ],
        }
