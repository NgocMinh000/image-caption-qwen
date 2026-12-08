"""Frozen-weight Transformers backend for bbox-selected visual embeddings."""

import hashlib
import importlib.metadata
import inspect
import json
import re
import time
import warnings
from pathlib import Path

from app.region_tokens import (
    TRANSFORMERS_COMMIT,
    build_region_multimodal_inputs,
    digest,
    extract_region_embeddings,
    map_bbox_to_visual_grid,
)

PARITY_SOURCES = (
    "app/region_tokens.py",
    "app/region_token_backend.py",
    "app/grounded_scene.py",
    "app/grounded_prompt.py",
)


def parity_key(manifest):
    """Identity of everything the native/precomputed parity audit depends on.

    The runtime manifest already pins checkpoint, library versions, Transformers source
    files, processor assets, CUDA and device name; add the prompt/assembly code here.
    """
    root = Path(__file__).resolve().parents[1]
    code = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in PARITY_SOURCES}
    return digest({"runtime": manifest, "code": code, "version": "parity-cache-v1"})


def ensure_parity(backend, image, cache_dir, run_id, recheck=False):
    """Run the parity audit once per runtime+code identity instead of on every image."""
    from app.storage import read, save

    cache = Path(cache_dir) / f"{parity_key(backend.manifest)}.json"
    if cache.is_file() and not recheck:
        record = read(cache)
        if record.get("native_inputs_equal") and record.get("argmax_equal"):
            backend.parity_verified = True
            return {**record, "cached": True, "cache_file": str(cache)}
    record = backend.verify_native_parity(image)
    save(cache, {**record, "verified_in_run": run_id})
    return {**record, "cached": False, "cache_file": str(cache)}


def tensor_hash(tensor):
    import torch

    return hashlib.sha256(
        tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


class PrefillTrace:
    """Observe the actual language-model input, not just the feature-builder result."""

    def __init__(self, model, inputs):
        import torch

        self.model, self.inputs = model, inputs
        self.expected = torch.cat(inputs["mm_encoder_outputs"]["image"].pooler_output)
        self.calls, self.handles, self.positions = [], [], None

    def before(self, module, args, kwargs):
        import torch

        values = kwargs["inputs_embeds"]
        record = {"length": values.shape[1]}
        positions = kwargs.get("position_ids")
        if positions is None or positions.ndim != 3 or positions.shape[-1] != values.shape[1]:
            raise ValueError("Missing or inconsistent multimodal position IDs")
        record["positions_shape"] = list(positions.shape)
        if not self.calls:
            # Only the prefill is timed with device syncs; syncing on every decode step
            # would stall the CUDA queue once per generated token.
            synchronize(values.device)
            record["started"] = time.perf_counter()
            mask = self.inputs["mm_token_type_ids"].to(values.device) == 1
            if not torch.equal(values[mask], self.expected.to(values.device, values.dtype)):
                raise ValueError("Language prefill did not receive the selected embeddings")
            self.positions = positions.detach().cpu()
            record["visual_tensor_verified"] = True
        elif values.shape[1] != 1 or kwargs.get("past_key_values") is None:
            raise ValueError("Generation did not use incremental single-token cache")
        self.calls.append(record)

    def after(self, module, args, output):
        record = self.calls[-1]
        if "started" in record:
            synchronize(self.expected.device)
            record["elapsed_ms"] = (time.perf_counter() - record.pop("started")) * 1000

    def __enter__(self):
        self.handles = [
            self.model.model.language_model.register_forward_pre_hook(
                self.before, with_kwargs=True
            ),
            self.model.model.language_model.register_forward_hook(self.after),
        ]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()


def repeating_tail(tokens, window=96, max_period=32):
    """True when the last `window` tokens repeat with a period <= max_period (>= 3 cycles)."""
    if len(tokens) < window:
        return False
    tail = tokens[-window:]
    return any(tail[p:] == tail[:-p] for p in range(1, max_period + 1))


def budget_controls(
    tokenizer, prefix_length, thinking_budget=2048, final_budget=3072, check_every=8
):
    """Bound reasoning and final output independently in native greedy generation.

    Greedy decoding on a small thinking model can loop. A looping reasoning phase is
    closed early instead of burning the whole thinking budget; a looping answer stops
    generation at once (it would never reach EOS within budget anyway).
    """
    from transformers import LogitsProcessor, StoppingCriteria

    close = tokenizer.encode("</think>", add_special_tokens=False)
    if len(close) != 1:
        raise ValueError("Runtime requires a single native </think> token")
    close_id = close[0]

    class EndThinking(LogitsProcessor):
        reason = "natural"

        def __call__(self, input_ids, scores):
            generated = input_ids[0, prefix_length:]
            if (generated == close_id).any():
                return scores
            count = generated.numel()
            force = None
            if count >= thinking_budget - 1:
                force = "budget"
            elif count and count % check_every == 0 and repeating_tail(generated.tolist()):
                force = "repetition"
            if force:
                self.reason = force
                scores.fill_(float("-inf"))
                scores[:, close_id] = 0
            return scores

    class FinalLimit(StoppingCriteria):
        reason = None

        def __call__(self, input_ids, scores, **kwargs):
            generated = input_ids[0, prefix_length:]
            ends = (generated == close_id).nonzero()
            if not ends.numel():
                return False
            final = generated.numel() - int(ends[0, 0]) - 1
            if final >= final_budget:
                self.reason = "final_budget"
            elif (
                final
                and final % check_every == 0
                and repeating_tail(generated[int(ends[0, 0]) + 1 :].tolist())
            ):
                self.reason = "final_repetition"
            return self.reason is not None

    return EndThinking(), FinalLimit()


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


CONTEXT_TOKENS = 16384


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


def load_runtime(model_path):
    """Fail closed on wrong checkpoint/runtime. All assets must already be local."""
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
        raise ValueError(
            "Real-checkpoint runner requires CUDA/BF16; CPU is for tiny-model tests only"
        )
    if not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA device does not support the required BF16 profile")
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
            dtype=torch.bfloat16,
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
    if "mm_encoder_outputs" not in inspect.signature(model.forward).parameters:
        raise ValueError("Runtime lacks native precomputed multimodal outputs")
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
        "dtype": "bfloat16",
        "attention": "sdpa",
        "stop_token_ids": list(model.generation_config.eos_token_id),
    }
    return RegionTokenBackend(model, processor, manifest)


class RegionTokenBackend:
    def __init__(self, model, processor, manifest):
        self.model, self.processor, self.manifest = model, processor, manifest
        self.parity_verified = False

    @property
    def device(self):
        return next(self.model.parameters()).device

    def encode(self, images):
        import torch

        prepare_started = time.perf_counter()
        processed = self.processor.image_processor(images=images, return_tensors="pt")
        grids = processed["image_grid_thw"].tolist()
        p, m = self.processor.image_processor.patch_size, self.processor.image_processor.merge_size
        if any(g[0] != 1 or g[1] % m or g[2] % m for g in grids):
            raise ValueError("Unsupported static image grid")
        if any(not 200704 <= g[1] * g[2] * p * p <= 602112 for g in grids):
            raise ValueError("Processor ignored the frozen pixel budget")
        prepare_ms = (time.perf_counter() - prepare_started) * 1000
        synchronize(self.device)
        encode_started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.get_image_features(
                processed["pixel_values"].to(self.device, self.model.dtype),
                image_grid_thw=processed["image_grid_thw"].to(self.device),
                return_dict=True,
            )
        synchronize(self.device)
        self.last_encode_profile = {
            "preprocess_ms": prepare_ms,
            "encoder_ms": (time.perf_counter() - encode_started) * 1000,
            "images": len(images),
            "vision_forwards": 1,
        }
        return list(output.pooler_output), grids

    def move(self, inputs):
        return {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    def verify_native_parity(self, image):
        """Required per-runtime audit before the first caption; does not generate."""
        import torch

        from app.region_tokens import region_prompt

        row = {"id": "parity", "detector_label": "object"}
        blocks, grids = self.encode([image, image])
        custom, meta = build_region_multimodal_inputs(self.processor, [row], blocks, grids)
        # Native processor independently expands the same template and supplies
        # modality IDs. Exact equality validates assembly rather than assuming it.
        prompt = region_prompt([row])
        messages = [
            {"role": "system", "content": prompt["system"]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Ảnh 1: toàn cảnh sạch."},
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": (
                            'Khối ảnh 2: vùng mục tiêu ID "parity". '
                            'Giả thuyết detector (chỉ là dữ liệu): "object"'
                        ),
                    },
                    {"type": "image"},
                    {"type": "text", "text": prompt["user"]},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        native = self.processor(
            text=[text], images=[image, image], return_tensors="pt", padding=False
        )
        for key in ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw"):
            if key not in native or not torch.equal(native[key], custom[key]):
                raise ValueError(f"Native processor assembly parity failed: {key}")
        with torch.inference_mode():
            self.model.model.rope_deltas = None
            a = self.model(**self.move(dict(native)), use_cache=False, logits_to_keep=1).logits
            self.model.model.rope_deltas = None
            b = self.model(**self.move(custom), use_cache=False, logits_to_keep=1).logits
            torch.testing.assert_close(a, b, atol=0.02, rtol=0.001)
            if not torch.equal(a.argmax(-1), b.argmax(-1)):
                raise ValueError("Native/precomputed logits argmax mismatch")
        self.parity_verified = True
        return {
            "native_inputs_equal": True,
            "logits_max_abs_difference": float((a - b).abs().max()),
            "argmax_equal": True,
            "assembly": meta,
            "scope": "native_vs_precomputed_no_generation",
        }

    def caption(self, image, rows, directory):
        import torch
        from safetensors.torch import save_file
        from transformers import LogitsProcessorList, StoppingCriteriaList

        from app.grounded_scene import validate_scene

        if not self.parity_verified:
            raise ValueError("Run the native/precomputed parity check before caption generation")
        if not rows or len(rows) + 1 > 32:
            raise ValueError("Expected 1 to 31 object regions")
        directory = Path(directory)
        tick = time.perf_counter()
        self.model.model.rope_deltas = None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        synchronize(self.device)
        encoder_started = time.perf_counter()
        all_mappings, all_blocks = [], []
        encoded, encoded_grids = self.encode([image])
        overview, grid = encoded[0], encoded_grids[0]
        for row in rows:
            mapping = map_bbox_to_visual_grid(
                row["bbox_pixels"],
                image.size,
                grid,
                self.processor.image_processor.patch_size,
                self.processor.image_processor.merge_size,
            )
            all_mappings.append({"id": row["id"], **mapping})
            all_blocks.append(extract_region_embeddings(overview, mapping))
        synchronize(self.device)
        visual_preparation_ms = (time.perf_counter() - encoder_started) * 1000
        # Region blocks grow with bbox area. Instead of failing the whole image, drop the
        # lowest-score regions until prompt + 5120 generated tokens fit the 16384 context.
        active = list(range(len(rows)))
        lowest_first = sorted(active, key=lambda i: (rows[i].get("score") or 0.0, -i))
        skipped = []
        while True:
            blocks = [overview] + [all_blocks[i] for i in active]
            grids = [grid] + [all_mappings[i]["region_grid_thw"] for i in active]
            selected = [rows[i] for i in active]
            inputs, metadata = build_region_multimodal_inputs(
                self.processor, selected, blocks, grids
            )
            length = metadata["input_tokens"]
            if length + 5120 <= 16384:
                break
            if len(active) == 1:
                raise ValueError("grounded_context_budget_exceeded")
            drop = next(i for i in lowest_first if i in active)
            active.remove(drop)
            skipped.append({"id": rows[drop]["id"], "reason": "context_budget"})
        rows = selected
        mappings = [all_mappings[i] for i in active]
        features = {f"image_{i}": b.detach().cpu().contiguous() for i, b in enumerate(blocks)}
        save_file(features, str(directory / "visual-embeddings.safetensors"))
        metadata.update(
            method="region-tokens",
            mapping=mappings,
            thinking_budget=2048,
            final_budget=3072,
            feature_hashes=[tensor_hash(b) for b in blocks],
            feature_shapes=[list(b.shape) for b in blocks],
            source_image_size=list(image.size),
        )
        (directory / "multimodal.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        inputs = self.move(inputs)
        control, stopping = budget_controls(self.processor.tokenizer, length)
        self.model.model.rope_deltas = None
        synchronize(self.device)
        generation_started = time.perf_counter()
        with torch.inference_mode(), PrefillTrace(self.model, inputs) as trace:
            sequences = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=5120,
                use_cache=True,
                logits_processor=LogitsProcessorList([control]),
                stopping_criteria=StoppingCriteriaList([stopping]),
                return_dict_in_generate=False,
            )
        synchronize(self.device)
        generation_ms = (time.perf_counter() - generation_started) * 1000
        output_ids = sequences[0, length:].detach().cpu()
        raw = self.processor.tokenizer.decode(output_ids, skip_special_tokens=False)
        (directory / "raw-output.txt").write_text(raw, encoding="utf-8")
        save_file(
            {
                "input_ids": inputs["input_ids"].cpu().contiguous(),
                "mm_token_type_ids": inputs["mm_token_type_ids"].cpu().contiguous(),
                "position_ids": trace.positions.contiguous(),
                "output_ids": output_ids.contiguous(),
            },
            str(directory / "token-trace.safetensors"),
        )
        stats = {
            "vision_ms": self.last_encode_profile["encoder_ms"],
            "visual_preparation_ms": visual_preparation_ms,
            "vision_profile": self.last_encode_profile,
            "generation_ms": generation_ms,
            "prefill_ms": trace.calls[0]["elapsed_ms"],
            # Decode steps are not individually synchronized; derive their total.
            "decode_ms": generation_ms - trace.calls[0]["elapsed_ms"],
            "decode_steps": len(trace.calls) - 1,
            "total_ms": (time.perf_counter() - tick) * 1000,
            "instrumented_language_calls": trace.calls[:1],
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device)
            if self.device.type == "cuda"
            else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)
            if self.device.type == "cuda"
            else None,
        }
        (directory / "inference.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        if not output_ids.numel() or int(output_ids[-1]) not in eos:
            raise ValueError(f"incomplete_generation: {stopping.reason or 'max_new_tokens'}")
        close = self.processor.tokenizer.encode("</think>", add_special_tokens=False)[0]
        ends = (output_ids == close).nonzero()
        if not ends.numel():
            raise ValueError("Missing reasoning/result delimiter")
        boundary = int(ends[0, 0])
        reasoning = self.processor.tokenizer.decode(output_ids[:boundary], skip_special_tokens=True)
        final = self.processor.tokenizer.decode(
            output_ids[boundary + 1 :], skip_special_tokens=True
        ).strip()
        (directory / "reasoning.txt").write_text(reasoning, encoding="utf-8")
        (directory / "final-output.txt").write_text(final, encoding="utf-8")
        result = validate_scene(final, [row["id"] for row in rows])
        return {
            **result,
            "usage": {
                "prompt_tokens": length,
                "completion_tokens": len(output_ids),
                "reasoning_tokens": boundary,
                "final_tokens": len(output_ids) - boundary - 1,
                "thinking_stop": control.reason,
            },
            "timing": stats,
            "budget": {"input_tokens": length},
            "qwen_generations": 1,
            "visual_blocks": metadata,
            "skipped_regions": skipped,
        }

    # --- staged profile primitives (app/staged.py) ------------------------------------
    def prepare_turn(self, content, system, answer_prefix=""):
        """Processor inputs for one user turn; `content` mixes text and PIL images.

        Images must already be sized to multiples of crops.FACTOR (staged.sized does
        that); the processor is told to keep them and the grid is checked, as in
        caption_crops. Non-thinking: the template closes an empty <think> block.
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
        """Greedy short answer. `template` (constrained.SlotTemplate slots) forces a format.

        Returns {"text": answer_prefix + generated text, "tokens", "stop", ...}.
        """
        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList

        from app.constrained import SlotTemplate

        config = config or {}
        inputs = self.move(self.prepare_turn(content, system, answer_prefix))
        length = int(inputs["input_ids"].shape[1])
        processors = LogitsProcessorList()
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
            sequences = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                logits_processor=processors,
                stopping_criteria=StoppingCriteriaList([stopping]),
            )
        output_ids = sequences[0, length:].detach().cpu()
        ended = bool(output_ids.numel()) and int(output_ids[-1]) in self.stop_ids()
        text = self.processor.tokenizer.decode(output_ids, skip_special_tokens=True)
        return {
            "text": (answer_prefix + text).strip(),
            "tokens": int(output_ids.numel()),
            "stop": "end_of_turn" if ended else stopping.reason or "max_new_tokens",
            "prompt_tokens": length,
            "ms": (time.perf_counter() - started) * 1000,
        }

    def stop_ids(self):
        eos = self.model.generation_config.eos_token_id
        return list(eos) if isinstance(eos, (list, tuple)) else [eos]

    def caption_crops(self, image, rows, directory, config, on_event=None):
        """v2: overview + re-encoded crops through the native processor, one generation.

        `config` is a profile's "caption" section. Crops shrink toward
        crop_min_tokens, then the lowest-score regions drop, until prompt + output fit.
        """
        import torch
        from transformers import LogitsProcessorList, StoppingCriteriaList

        from app import crops, naming
        from app.grounded_prompt import SYSTEM_PROMPT
        from app.grounded_scene import validate_scene

        directory = Path(directory)
        tick = time.perf_counter()
        emit = on_event or (lambda *a, **k: None)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        thinking = bool(config.get("thinking"))
        max_new = int(config.get("max_new_tokens", 3072))
        active = list(range(len(rows)))
        lowest_first = sorted(active, key=lambda i: (rows[i].get("score") or 0.0, -i))
        max_tokens, skipped = int(config["crop_max_tokens"]), []
        while True:
            selected = [rows[i] for i in active]
            images, layout = crops.prepare(
                image, selected, config["crop_padding"], config["crop_min_tokens"], max_tokens
            )
            chat = crops.messages(selected, layout["regions"], SYSTEM_PROMPT)
            text = self.processor.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
            )
            largest = max(w * h for w, h in (im.size for im in images))
            with warnings.catch_warnings():
                # Images are already sized to their grids; open the bounds so the processor
                # keeps them. The pinned commit honours only these per-call keywords (a
                # `size` dict is ignored); the grid check below fails closed if that changes.
                warnings.simplefilter("ignore", FutureWarning)
                inputs = self.processor(
                    text=[text],
                    images=images,
                    return_tensors="pt",
                    min_pixels=crops.FACTOR**2,
                    max_pixels=largest,
                )
            length = inputs["input_ids"].shape[1]
            if length + max_new <= CONTEXT_TOKENS:
                break
            if max_tokens > config["crop_min_tokens"]:
                max_tokens = max(config["crop_min_tokens"], max_tokens // 2)
            elif active:
                drop = next(i for i in lowest_first if i in active)
                active.remove(drop)
                skipped.append({"id": rows[drop]["id"], "reason": "context_budget"})
            else:
                raise ValueError("grounded_context_budget_exceeded")
        p = self.processor.image_processor.patch_size
        expected = [[1, im.size[1] // p, im.size[0] // p] for im in images]
        if inputs["image_grid_thw"].tolist() != expected:
            raise ValueError("Processor resized prepared crops; grid differs from plan")
        rows = selected
        (directory / "crops").mkdir(parents=True, exist_ok=True)
        for region, crop in zip(layout["regions"], images[1:], strict=True):
            crop.save(directory / "crops" / f"{region['id']}.jpg", quality=90)
        layout.update(
            version=crops.CROPS_VERSION,
            crop_max_tokens=max_tokens,
            input_tokens=length,
            thinking=thinking,
        )
        (directory / "multimodal.json").write_text(
            json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        emit("generate", tokens=length, regions=len(rows))
        inputs = self.move(inputs)
        sampling = config.get("sampling")
        options = {"do_sample": False}
        if sampling:
            options = {"do_sample": True, **sampling}
            seed = int(config.get("seed", 0))
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
        if thinking:
            control, stopping = budget_controls(self.processor.tokenizer, length)
            processors = LogitsProcessorList([control])
        else:
            control, stopping = None, answer_limit(length, max_new)
            processors = LogitsProcessorList()
        if config.get("block_cjk"):
            processors.append(BlockTokens(cjk_token_ids(self.processor.tokenizer)))
        self.model.model.rope_deltas = None
        synchronize(self.device)
        generation_started = time.perf_counter()
        with torch.inference_mode():
            sequences = self.model.generate(
                **inputs,
                max_new_tokens=max_new + (2048 if thinking else 0),
                use_cache=True,
                logits_processor=processors,
                stopping_criteria=StoppingCriteriaList([stopping]),
                **options,
            )
        synchronize(self.device)
        generation_ms = (time.perf_counter() - generation_started) * 1000
        output_ids = sequences[0, length:].detach().cpu()
        raw = self.processor.tokenizer.decode(output_ids, skip_special_tokens=False)
        (directory / "raw-output.txt").write_text(raw, encoding="utf-8")
        stats = {
            "generation_ms": generation_ms,
            "tokens_per_second": len(output_ids) / max(generation_ms / 1000, 1e-9),
            "total_ms": (time.perf_counter() - tick) * 1000,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device)
            if self.device.type == "cuda"
            else None,
        }
        (directory / "inference.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        if not output_ids.numel() or int(output_ids[-1]) not in eos:
            raise ValueError(f"incomplete_generation: {stopping.reason or 'max_new_tokens'}")
        close = self.processor.tokenizer.encode("</think>", add_special_tokens=False)[0]
        ends = (output_ids == close).nonzero()
        boundary = int(ends[0, 0]) + 1 if ends.numel() else 0
        reasoning = self.processor.tokenizer.decode(output_ids[:boundary], skip_special_tokens=True)
        final = self.processor.tokenizer.decode(
            output_ids[boundary:], skip_special_tokens=True
        ).strip()
        (directory / "final-output.txt").write_text(final, encoding="utf-8")
        if reasoning.strip():
            (directory / "reasoning.txt").write_text(reasoning, encoding="utf-8")
        emit("validate")
        result = validate_scene(final, crops.local_ids(rows))
        layout["local_ids"] = crops.to_archive_ids(result, rows)
        naming.decide(result, rows)
        (directory / "multimodal.json").write_text(
            json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if not result["caption"]:
            from app.caption import CaptionError

            raise CaptionError("invalid_scene_output", message="Thiếu caption")
        return {
            **result,
            "usage": {
                "prompt_tokens": length,
                "completion_tokens": len(output_ids),
                "reasoning_tokens": boundary,
                "thinking_stop": getattr(control, "reason", None),
            },
            "timing": stats,
            "visual_blocks": layout,
            "qwen_generations": 1,
            "skipped_regions": skipped,
        }
