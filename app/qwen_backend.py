"""Qwen3.5 runtime for the staged profile: load the pinned checkpoint, score, write.

Two primitives serve every question app/staged.py asks: `letter_probabilities`
(one forward, the probability of each answer letter) and `write` (a short greedy
answer, optionally forced into a template by app/constrained.py). Thinking is off.
"""

import hashlib
import importlib.metadata
import inspect
import json
import re
import time
import warnings
from pathlib import Path

# Transformers is installed from this commit (requirements-region-tokens.txt).
TRANSFORMERS_COMMIT = "fd3cf0140de03f7619ac95b5cfed05b711ff9e22"


def repeating_tail(tokens, window=96, max_period=32):
    """True when the last `window` tokens repeat with a period <= max_period (>= 3 cycles)."""
    if len(tokens) < window:
        return False
    tail = tokens[-window:]
    return any(tail[p:] == tail[:-p] for p in range(1, max_period + 1))


CJK = re.compile(
    "[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]"
)


def cjk_token_ids(tokenizer):
    """Vocabulary IDs whose text holds Chinese, Japanese or Korean characters.

    Qwen drifts into Chinese mid-sentence ("áo sơ mi格子"); the output is Vietnamese
    only, so these tokens are never needed. Cached per tokenizer file hash.
    """
    vocab = tokenizer.get_vocab()
    key = hashlib.sha256(json.dumps(sorted(vocab.items())).encode()).hexdigest()[:16]
    cache = Path.home() / ".cache" / "qwen-region-caption" / f"cjk-{key}.json"
    try:
        return json.loads(cache.read_text())
    except (OSError, ValueError):
        pass
    ids = sorted(vocab.values())
    texts = tokenizer.batch_decode([[i] for i in ids])
    blocked = [i for i, text in zip(ids, texts, strict=True) if CJK.search(text)]
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(blocked))
    except OSError:
        pass
    return blocked


class BlockTokens:
    """Logits processor giving the listed token IDs -inf."""

    def __init__(self, token_ids):
        self.token_ids = list(token_ids)
        self.index = None

    def __call__(self, input_ids, scores):
        import torch

        if self.index is None or self.index.device != scores.device:
            self.index = torch.tensor(self.token_ids, dtype=torch.long, device=scores.device)
        scores.index_fill_(1, self.index[self.index < scores.shape[1]], float("-inf"))
        return scores


def answer_limit(prefix_length, final_budget, check_every=8):
    """Non-thinking stop: the answer budget, or a repeating tail (a loop never ends)."""
    from transformers import StoppingCriteria

    class AnswerLimit(StoppingCriteria):
        reason = None

        def __call__(self, input_ids, scores, **kwargs):
            generated = input_ids[0, prefix_length:]
            count = generated.numel()
            if count >= final_budget:
                self.reason = "final_budget"
            elif count and count % check_every == 0 and repeating_tail(generated.tolist()):
                self.reason = "final_repetition"
            return self.reason is not None

    return AnswerLimit()


def configure_stop_tokens(model, tokenizer):
    """Stop at the end of the assistant turn.

    The pinned Huihui revision ships no generation_config.json, so Transformers derives
    eos_token_id from config.json: <|endoftext|> only. The chat template ends a turn with
    <|im_end|>, so without this the model writes past its answer into an invented next
    turn until the token budget runs out.
    """
    stops = []
    for token in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if not isinstance(token_id, int) or token_id == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer lacks the stop token {token}")
        stops.append(token_id)
    model.generation_config.eos_token_id = stops
    model.generation_config.pad_token_id = stops[1]
    return stops


DTYPES = ("bfloat16", "float16")


def runtime_dtype(capability=None, requested=None):
    """The compute dtype: QWEN_DTYPE if set, else BF16 on GPUs with BF16 hardware.

    Volta (V100, compute capability 7.x) has no BF16 units: torch emulates BF16 there,
    slowly, and reports it as supported. FP16 runs on its tensor cores instead.
    """
    import os

    requested = requested if requested is not None else os.environ.get("QWEN_DTYPE")
    if requested:
        if requested not in DTYPES:
            raise ValueError(f"QWEN_DTYPE must be one of {', '.join(DTYPES)}")
        return requested
    if capability is None:
        import torch

        capability = torch.cuda.get_device_capability()
    return "bfloat16" if capability[0] >= 8 else "float16"


def load_runtime(model_path):
    """Fail closed on wrong checkpoint/runtime. All assets must already be local."""
    import os

    # Hub kernels (fla for Gated DeltaNet) are Triton code built on first use; servers
    # without a C compiler cannot build them, and the PyTorch path gives the same answer.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    import torch
    from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

    from app.checkpoint import checkpoint_identity

    model_path = Path(model_path).resolve()
    identity = checkpoint_identity(model_path)
    distribution = importlib.metadata.distribution("transformers")
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    if TRANSFORMERS_COMMIT not in json.dumps(direct):
        raise ValueError("Install requirements-region-tokens.txt in the isolated runtime")
    config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    v = config.vision_config
    # The merger projects into the language model's width: 2048 for 2B, 2560 for 4B.
    if (config.model_type, v.patch_size, v.spatial_merge_size, v.out_hidden_size) != (
        "qwen3_5",
        16,
        2,
        config.text_config.hidden_size,
    ) or getattr(v, "deepstack_visual_indexes", []):
        raise ValueError("Checkpoint architecture differs from the audited Huihui profile")
    if not torch.cuda.is_available():
        raise ValueError("Real-checkpoint runner requires CUDA; CPU is for tiny-model tests only")
    dtype = runtime_dtype()
    if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA device does not support BF16; set QWEN_DTYPE=float16")
    processor = AutoProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        min_pixels=200704,
        max_pixels=602112,
    )
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=getattr(torch, dtype),
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    model.requires_grad_(False)
    configure_stop_tokens(model, processor.tokenizer)
    if (processor.image_processor.patch_size, processor.image_processor.merge_size) != (16, 2):
        raise ValueError("Processor patch/merge differs from checkpoint")
    if processor.tokenizer.convert_tokens_to_ids(processor.image_token) != config.image_token_id:
        raise ValueError("Tokenizer and checkpoint image token IDs differ")
    runtime_files = [
        inspect.getfile(type(model)),
        inspect.getfile(type(model.model.visual)),
        inspect.getfile(type(processor)),
        inspect.getfile(type(processor.image_processor)),
    ]
    assets = [
        p
        for p in model_path.iterdir()
        if p.is_file() and (p.suffix == ".json" or "template" in p.name or p.name == "merges.txt")
    ]
    manifest = {
        "checkpoint": identity,
        "transformers_commit": TRANSFORMERS_COMMIT,
        "versions": {
            p: importlib.metadata.version(p)
            for p in (
                "transformers",
                "torch",
                "safetensors",
                "pillow",
                "numpy",
                "tokenizers",
            )
        },
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "processor_class": type(processor).__name__,
        "image_processor_class": type(processor.image_processor).__name__,
        "tokenizer_class": type(processor.tokenizer).__name__,
        "runtime_sources": {
            str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in runtime_files
        },
        "asset_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in assets},
        "weights_frozen": True,
        "dtype": dtype,
        "attention": "sdpa",
        "stop_token_ids": list(model.generation_config.eos_token_id),
    }
    return QwenBackend(model, processor, manifest)


class QwenBackend:
    def __init__(self, model, processor, manifest):
        self.model, self.processor, self.manifest = model, processor, manifest

    @property
    def device(self):
        return next(self.model.parameters()).device

    def move(self, inputs):
        return {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    def prepare_turn(self, content, system, answer_prefix=""):
        """Processor inputs for one user turn; `content` mixes text and PIL images.

        Images must already be sized to multiples of crops.FACTOR (views.sized does
        that); the processor is told to keep them and the grid is checked.
        Non-thinking: the template closes an empty <think> block.
        `answer_prefix` is text the answer is forced to start with.
        """
        from app import crops

        images = [part for part in content if not isinstance(part, str)]
        chat = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": part} if isinstance(part, str) else {"type": "image"}
                    for part in content
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        options = {}
        if images:
            options = {
                "images": images,
                "min_pixels": crops.FACTOR**2,
                "max_pixels": max(w * h for w, h in (im.size for im in images)),
            }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            inputs = self.processor(text=[text + answer_prefix], return_tensors="pt", **options)
        if images:
            p = self.processor.image_processor.patch_size
            expected = [[1, im.size[1] // p, im.size[0] // p] for im in images]
            if inputs["image_grid_thw"].tolist() != expected:
                raise ValueError("Processor resized prepared images; grid differs from plan")
        return inputs

    def letter_tokens(self, letters):
        ids = [self.processor.tokenizer.encode(x, add_special_tokens=False) for x in letters]
        if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(ids):
            raise ValueError("Answer letters must be distinct single tokens")
        return [i[0] for i in ids]

    def letter_probabilities(self, content, letters, system):
        """P(first answer token = letter), renormalized over `letters`; one forward.

        Scoring the answer letter instead of reading generated text means the answer is
        always one of the options and comes with a probability (multiple choice scored
        by likelihood, as in DA-HOI and VQAScore). `mass` is how much of the full
        distribution the letters got: a low value means the model wanted to say
        something else.
        """
        import torch

        ids = self.letter_tokens(letters)
        inputs = self.move(self.prepare_turn(content, system))
        self.model.model.rope_deltas = None
        with torch.inference_mode():
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
        full = torch.softmax(logits.float(), dim=-1)
        chosen = full[ids]
        return {
            "probs": (chosen / chosen.sum().clamp_min(1e-12)).tolist(),
            "mass": float(chosen.sum()),
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
        }

    def write(self, content, system, max_new_tokens, answer_prefix="", template=None, config=None):
        """Greedy short answer. `template` forces a format:

        {"slots": [...]}            constrained.SlotTemplate, "Name: value" lines;
        {"next_field": callable}    constrained.EnumTemplate, a JSON object of enum
                                    values; the answer then has "fields",
                                    {field: {"value", "p"}}.

        Returns {"text": answer_prefix + generated text, "tokens", "stop", ...}.
        """
        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList

        from app.constrained import SlotTemplate

        config = config or {}
        inputs = self.move(self.prepare_turn(content, system, answer_prefix))
        length = int(inputs["input_ids"].shape[1])
        processors = LogitsProcessorList()
        if template and "next_field" in template:
            return self.write_enum(inputs, length, template, answer_prefix)
        if template:
            slots = SlotTemplate(
                self.processor.tokenizer,
                length,
                template["slots"],
                self.stop_ids(),
                template.get("max_value_tokens", 16),
            )
            processors.append(slots)
            # The template ends the turn itself; the budget only has to let it.
            max_new_tokens = max(max_new_tokens, slots.budget)
        if config.get("block_cjk"):
            processors.append(BlockTokens(cjk_token_ids(self.processor.tokenizer)))
        stopping = answer_limit(length, max_new_tokens)
        self.model.model.rope_deltas = None
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                logits_processor=processors,
                stopping_criteria=StoppingCriteriaList([stopping]),
                return_dict_in_generate=True,
            )
        output_ids = output.sequences[0, length:].detach().cpu()
        ended = bool(output_ids.numel()) and int(output_ids[-1]) in self.stop_ids()
        text = self.processor.tokenizer.decode(output_ids, skip_special_tokens=True)
        answer = {
            "text": (answer_prefix + text).strip(),
            "tokens": int(output_ids.numel()),
            "stop": "end_of_turn" if ended else stopping.reason or "max_new_tokens",
            "prompt_tokens": length,
            "ms": (time.perf_counter() - started) * 1000,
        }
        return answer

    def write_enum(self, inputs, length, template, answer_prefix=""):
        """An EnumTemplate answer by jump-forward decoding (constrained.jump_forward)."""
        from app.constrained import EnumTemplate, jump_forward

        enum = EnumTemplate(
            self.processor.tokenizer, length, template["next_field"], self.stop_ids()
        )
        started = time.perf_counter()
        tokens, fields, forwards = jump_forward(self.model, inputs, enum)
        text = self.processor.tokenizer.decode(tokens, skip_special_tokens=True)
        return {
            "text": (answer_prefix + text).strip(),
            "tokens": len(tokens),
            "forwards": forwards,
            "stop": "end_of_turn",
            "prompt_tokens": length,
            "ms": (time.perf_counter() - started) * 1000,
            "fields": fields,
        }

    def stop_ids(self):
        eos = self.model.generation_config.eos_token_id
        return list(eos) if isinstance(eos, (list, tuple)) else [eos]
