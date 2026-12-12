"""G3: EnumTemplate forces a JSON object of enum values, on the real 4B tokenizer."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from app.constrained import EnumTemplate  # noqa: E402

ASSETS = Path(__file__).parents[1] / "assets/region-token-processor"


@pytest.fixture(scope="module")
def tokenizer():
    return transformers.AutoTokenizer.from_pretrained(ASSETS, local_files_only=True)


@pytest.fixture(scope="module")
def tiny(tokenizer):
    """A random two-layer causal LM over the real vocabulary."""
    config = transformers.Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(config).eval()


def stops(tokenizer):
    return [tokenizer.convert_tokens_to_ids("<|im_end|>")]


PERSON = {
    "pose": ("standing", "sitting", "on_vehicle", "unknown"),
    "upper_type": ("short_sleeve", "long_sleeve", "jacket", "raincoat", "uniform", "unknown"),
    "lower_type": ("long_pants", "shorts", "skirt", "unknown"),
}


def fixed(fields):
    def next_field(chosen):
        for name, values in fields.items():
            if name not in chosen:
                return name, values
        return None

    return next_field


def generate(model, tokenizer, next_field, seed):
    prompt = tokenizer("Describe:", return_tensors="pt")
    length = prompt["input_ids"].shape[1]
    template = EnumTemplate(tokenizer, length, next_field, stops(tokenizer))
    torch.manual_seed(seed)
    with torch.inference_mode():
        out = model.generate(
            **prompt,
            do_sample=True,  # random paths through the trie, not one greedy answer
            top_k=0,
            max_new_tokens=template.budget,
            logits_processor=transformers.LogitsProcessorList([template]),
            eos_token_id=stops(tokenizer),
            pad_token_id=stops(tokenizer)[0],
            output_scores=True,
            return_dict_in_generate=True,
        )
    tokens = out.sequences[0, length:].tolist()
    steps = [s[0] for s in out.scores]
    return template, tokens, steps


@pytest.mark.parametrize("seed", range(6))
def test_values_always_belong_to_their_enum_and_the_turn_ends(tiny, tokenizer, seed):
    template, tokens, steps = generate(tiny, tokenizer, fixed(PERSON), seed)
    assert tokens[-1] == stops(tokenizer)[0]
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    answer = json.loads(text)
    assert list(answer) == list(PERSON)
    assert all(answer[k] in PERSON[k] for k in PERSON)
    fields = template.read(tokens, steps)
    assert {k: v["value"] for k, v in fields.items()} == answer
    assert all(0.0 < v["p"] <= 1.0 for v in fields.values())


def test_values_sharing_a_prefix_end_on_the_quote(tokenizer):
    # "short" is a token prefix of "short_sleeve" and of "shorts": the trie needs the
    # closing quote to tell them apart.
    template = EnumTemplate(tokenizer, 0, fixed({"x": ("short", "shorts")}), stops(tokenizer))
    opening = template.literal('{"x": "')
    value = [*tokenizer.encode("short", add_special_tokens=False), *template.quote]
    chosen, action, allowed, _ = template.walk(opening + value)
    assert chosen == {"x": "short"} and action == "force"
    assert allowed == template.literal("}")[:1]


def test_the_next_field_can_follow_the_class(tiny, tokenizer):
    def next_field(chosen):
        if "class" not in chosen:
            return "class", ("person", "background")
        if chosen["class"] == "person" and "mask" not in chosen:
            return "mask", ("yes", "no", "unknown")
        return None

    seen = set()
    for seed in range(12):
        _, tokens, _ = generate(tiny, tokenizer, next_field, seed)
        answer = json.loads(tokenizer.decode(tokens, skip_special_tokens=True))
        seen.add(answer["class"])
        if answer["class"] == "background":
            assert answer == {"class": "background"}
        else:
            assert answer["mask"] in ("yes", "no", "unknown")
    assert seen == {"person", "background"}  # both branches were exercised


def test_confidence_is_the_chosen_values_share_among_allowed_tokens(tokenizer):
    template = EnumTemplate(tokenizer, 0, fixed({"answer": ("yes", "no")}), stops(tokenizer))
    opening = template.literal('{"answer": "')
    yes = tokenizer.encode("yes", add_special_tokens=False)
    no = tokenizer.encode("no", add_special_tokens=False)
    assert len(yes) == len(no) == 1
    tokens = [*opening, *yes, *template.quote, *template.literal("}"), stops(tokenizer)[0]]
    steps = [torch.zeros(len(tokenizer)) for _ in tokens]
    steps[len(opening)][yes[0]] = 3.0  # e^3 / (e^3 + e^0) = 0.9526
    fields = template.read(tokens, steps)
    assert fields["answer"]["value"] == "yes"
    assert fields["answer"]["p"] == pytest.approx(0.9526, abs=1e-4)


def test_tokens_off_the_template_are_refused(tokenizer):
    template = EnumTemplate(tokenizer, 0, fixed({"a": ("yes", "no")}), stops(tokenizer))
    wrong = [*template.literal('{"a": "'), *tokenizer.encode("maybe", add_special_tokens=False)]
    with pytest.raises(ValueError):
        template.walk(wrong)


def test_jump_forward_matches_token_by_token_greedy_with_fewer_forwards(tiny, tokenizer):
    from app.constrained import jump_forward

    prompt = tokenizer("Describe:", return_tensors="pt")
    length = prompt["input_ids"].shape[1]
    template = EnumTemplate(tokenizer, length, fixed(PERSON), stops(tokenizer))
    with torch.inference_mode():
        out = tiny.generate(
            **prompt,
            do_sample=False,
            max_new_tokens=template.budget,
            logits_processor=transformers.LogitsProcessorList([template]),
            eos_token_id=stops(tokenizer),
            pad_token_id=stops(tokenizer)[0],
            output_scores=True,
            return_dict_in_generate=True,
        )
    greedy = out.sequences[0, length:].tolist()
    expected = template.read(greedy, [s[0] for s in out.scores])
    tokens, fields, forwards = jump_forward(tiny, dict(prompt), template)
    assert tokens == greedy
    assert {k: v["value"] for k, v in fields.items()} == {
        k: v["value"] for k, v in expected.items()
    }
    for name in PERSON:
        assert fields[name]["p"] == pytest.approx(expected[name]["p"], rel=1e-3)
    assert forwards < len(greedy) / 2  # one forward per choice, not per token
