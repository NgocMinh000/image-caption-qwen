"""Model substitutes shared by pipeline tests."""

import re
import time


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


def person_backend():
    """A staged model that confirms a person and writes a one-sentence caption."""
    from app.staged import option_text

    return StagedBackend(
        prefer=[option_text("person")],
        texts={"person": "Người: đàn ông", "Viết 1 đến 3 câu": "Một người đứng."},
    )


def wait(client, job_id):
    """Poll the web lab until a job ends."""
    for _ in range(200):
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in ("ok", "error"):
            return body
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def tiny_model(real_tokens=False):
    """A random two-layer Qwen3.5 on the pinned Transformers modules; no download."""
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(42)
    config = Qwen3_5Config(
        image_token_id=240,
        video_token_id=241,
        vision_start_token_id=242,
        vision_end_token_id=243,
        text_config={
            "vocab_size": 256,
            "hidden_size": 64,
            "intermediate_size": 96,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 2],
                "mrope_interleaved": True,
            },
            "pad_token_id": 0,
            "eos_token_id": None,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_heads": 4,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
        },
    )
    if real_tokens:
        config.image_token_id = 248056
        config.video_token_id = 248057
        config.vision_start_token_id = 248053
        config.vision_end_token_id = 248054
        config.text_config.vocab_size = 248320
    return Qwen3_5ForConditionalGeneration(config).eval().requires_grad_(False)


class EnumBackend:
    """Answers v4's constrained questions from a script, like a model would.

    `answers(prompt, field, values)` returns the value to pick (or None: the first of
    `values` that is "unknown", else the first value); free writes return
    `texts[key]` for the first key found in the prompt. Every call is kept in
    `calls` as (kind, prompt, details).
    """

    def __init__(self, answers=None, texts=None, p=0.9):
        self.answers, self.texts, self.p = answers or (lambda *a: None), dict(texts or {}), p
        self.calls = []
        self.manifest = {"checkpoint": {"repo_id": "fixture"}, "dtype": "float16"}

    def write(self, content, system, max_new_tokens, answer_prefix="", template=None, config=None):
        import json

        prompt = content[-1]
        if template and "next_field" in template:
            chosen, fields = {}, {}
            while (field := template["next_field"](dict(chosen))) is not None:
                name, values = field
                value = self.answers(prompt, name, values)
                if value not in values:
                    value = "unknown" if "unknown" in values else values[0]
                chosen[name] = value
                fields[name] = {"value": value, "p": self.p}
            self.calls.append(("enum", prompt, chosen))
            text = json.dumps(chosen)
            return {"text": text, "tokens": 9, "stop": "end_of_turn", "fields": fields, "ms": 1}
        key = next((k for k in self.texts if k in prompt), None)
        text = answer_prefix + (self.texts.get(key, "") if key else "")
        self.calls.append(("write", prompt, None))
        return {"text": text, "tokens": 5, "stop": "end_of_turn", "ms": 1}
