"""Real pinned Transformers modules and tiny random weights; never downloads weights."""

import importlib.util
import os
from pathlib import Path

import pytest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
    pytest.skip("Requires the isolated region-token runtime", allow_module_level=True)

import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutputWithPooling

from app.region_token_backend import PrefillTrace
from app.region_tokens import extract_region_embeddings, map_bbox_to_visual_grid


def tiny_model(real_tokens=False):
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


def inputs_for(blocks, grids):
    ids = [1]
    for block in blocks:
        ids.extend([242, *([240] * len(block)), 243, 2])
    ids = torch.tensor([ids])
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": (ids == 240).long(),
        "image_grid_thw": torch.tensor(grids),
        "mm_encoder_outputs": {"image": BaseModelOutputWithPooling(pooler_output=tuple(blocks))},
    }


def test_sentinel_selection_overlap_reversal_and_full_image_identity():
    features = torch.arange(24 * 8, dtype=torch.float32).reshape(24, 8)
    full = map_bbox_to_visual_grid([0, 0, 960, 640], (960, 640), [1, 8, 12])
    assert torch.equal(extract_region_embeddings(features, full), features)
    boxes = [[160, 160, 480, 480], [320, 320, 640, 640]]
    selected = [
        extract_region_embeddings(features, map_bbox_to_visual_grid(b, (960, 640), [1, 8, 12]))
        for b in boxes
    ]
    assert torch.equal(selected[0], features[[7, 8, 13, 14]])
    assert torch.equal(selected[1], features[[14, 15, 20, 21]])
    assert torch.equal(selected[0][-1], selected[1][0])
    assert not torch.equal(selected[0], selected[1])


def test_actual_vision_features_parity_prefill_and_incremental_mrope_cache():
    model = tiny_model()
    pixels, grid = torch.rand(24, 3 * 2 * 16 * 16), torch.tensor([[1, 4, 6]])
    with torch.inference_mode():
        features = model.get_image_features(
            pixels, image_grid_thw=grid, return_dict=True
        ).pooler_output[0]
        inputs = inputs_for([features], grid.tolist())
        native = {k: v for k, v in inputs.items() if k != "mm_encoder_outputs"}
        native["pixel_values"] = pixels
        model.model.rope_deltas = None
        a = model(**native, use_cache=False).logits
        model.model.rope_deltas = None
        b = model(**inputs, use_cache=False).logits
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        mapping = map_bbox_to_visual_grid([32, 0, 96, 32], (96, 64), [1, 4, 6])
        region = extract_region_embeddings(features, mapping)
        regional = inputs_for([features, region], [[1, 4, 6], mapping["region_grid_thw"]])
        for _ in range(2):
            model.model.rope_deltas = None
            with PrefillTrace(model, regional) as trace:
                output = model.generate(
                    **regional,
                    max_new_tokens=3,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=None,
                    pad_token_id=0,
                )
            assert output.shape[1] == regional["input_ids"].shape[1] + 3
            assert trace.calls[0]["visual_tensor_verified"]
            assert [c["length"] for c in trace.calls[1:]] == [1, 1]
            assert "elapsed_ms" in trace.calls[0]
            assert all("elapsed_ms" not in c for c in trace.calls[1:])  # no per-token sync
            # Pinned runtime adds a text-position plane alongside T/H/W.
            assert trace.positions.shape == (4, 1, regional["input_ids"].shape[1])


def test_prefill_rejects_wrong_tensor_and_removes_hooks():
    model = tiny_model()
    features = torch.rand(6, 64)
    inputs = inputs_for([features], [[1, 4, 6]])
    with torch.inference_mode(), pytest.raises(ValueError, match="did not receive"):
        with PrefillTrace(model, inputs):
            changed = inputs_for([features + 1], [[1, 4, 6]])
            model(**changed)
    assert not model.model.language_model._forward_pre_hooks


def test_thinking_and_final_budgets_are_independent():
    from app.region_token_backend import budget_controls

    class Tokenizer:
        def encode(self, *args, **kwargs):
            return [9]

    control, stop = budget_controls(Tokenizer(), 1, thinking_budget=3, final_budget=2)
    scores = torch.zeros(1, 16)
    control(torch.tensor([[1, 4, 5]]), scores)
    assert scores.argmax(-1).item() == 9
    assert torch.isneginf(scores[0, 0])
    assert not stop(torch.tensor([[1, 4, 5, 9, 6]]), None)
    assert stop(torch.tensor([[1, 4, 5, 9, 6, 7]]), None)


@pytest.fixture
def actual_processor():
    from transformers import AutoProcessor

    path = Path(
        os.environ.get(
            "REGION_PROCESSOR_ASSETS",
            str(Path(__file__).parents[1] / "assets/region-token-processor"),
        )
    )
    if not path.exists():
        pytest.skip("Supply processor-only assets from the pinned checkpoint for this audit")
    return AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, min_pixels=200704, max_pixels=602112
    )


def test_actual_processor_patch_packing_matches_merged_row_major_order(actual_processor):
    import numpy as np
    from PIL import Image

    # Each merged 32x32 cell has a distinct value. Native patch packing must
    # produce four consecutive patch rows from that same cell, in raster order.
    pixels = np.zeros((64, 96, 3), dtype=np.uint8)
    for y in range(2):
        for x in range(3):
            pixels[y * 32 : (y + 1) * 32, x * 32 : (x + 1) * 32] = y * 3 + x
    output = actual_processor.image_processor(
        images=[Image.fromarray(pixels)],
        do_resize=False,
        do_normalize=False,
        do_rescale=False,
        return_tensors="pt",
    )
    assert output["image_grid_thw"].tolist() == [[1, 4, 6]]
    packed = output["pixel_values"].reshape(6, 4, -1)
    for index in range(6):
        assert (packed[index] == index).all()


def test_actual_tokenizer_placeholder_modality_and_logits_parity(actual_processor):
    from PIL import Image

    from app.region_token_backend import RegionTokenBackend

    backend = RegionTokenBackend(tiny_model(real_tokens=True), actual_processor, {})
    result = backend.verify_native_parity(Image.new("RGB", (96, 64), (29, 104, 190)))
    assert result["native_inputs_equal"] and result["argmax_equal"]
    assert result["logits_max_abs_difference"] == 0
    assert backend.parity_verified


def test_backend_runs_real_prefill_with_forced_fixture_output(
    actual_processor, tmp_path, monkeypatch
):
    import json

    from PIL import Image
    from safetensors.torch import load_file
    from transformers import LogitsProcessor, LogitsProcessorList

    from app.region_token_backend import RegionTokenBackend, configure_stop_tokens

    model = tiny_model(real_tokens=True)
    configure_stop_tokens(model, actual_processor.tokenizer)  # what load_runtime does
    backend = RegionTokenBackend(model, actual_processor, {})
    backend.parity_verified = True  # independently audited in the parity test
    fixture = {
        "caption": "Túi.",
        "relations": [],
        "objects": [
            {
                "id": "a",
                "name_vi": "Túi",
                "description_vi": "Màu trắng.",
                "status": "confirmed",
                "duplicate_of": None,
            }
        ],
    }
    fixture_ids = actual_processor.tokenizer.encode(
        "</think>\n" + json.dumps(fixture, ensure_ascii=False), add_special_tokens=False
    )
    # End the turn with <|im_end|>, then keep "writing" an invented next turn: generation
    # must stop at the turn end, never reach these tokens.
    fixture_ids.append(actual_processor.tokenizer.convert_tokens_to_ids("<|im_end|>"))
    fixture_ids += actual_processor.tokenizer.encode(
        "\n<|im_start|>user\nTiếp tục", add_special_tokens=False
    )
    original = model.generate
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        prefix = kwargs["input_ids"].shape[1]

        class FixtureOutput(LogitsProcessor):
            def __call__(self, ids, scores):
                scores.fill_(float("-inf"))
                scores[:, fixture_ids[ids.shape[1] - prefix]] = 0
                return scores

        kwargs["logits_processor"] = LogitsProcessorList([FixtureOutput()])
        return original(**kwargs)

    monkeypatch.setattr(model, "generate", generate)
    rows = [{"id": "a", "detector_label": "bag", "bbox_pixels": [0, 0, 32, 32]}]
    result = backend.caption(Image.new("RGB", (96, 64), "white"), rows, tmp_path)
    assert len(calls) == 1 and result["qwen_generations"] == 1
    assert result["caption"] == "Túi."  # forced fixture, not recognition evidence
    assert (tmp_path / "raw-output.txt").read_text(encoding="utf-8").endswith("<|im_end|>")
    assert result["timing"]["instrumented_language_calls"][0]["visual_tensor_verified"]
    assert load_file(tmp_path / "token-trace.safetensors")["position_ids"].shape[0] == 4
    tensors = load_file(tmp_path / "visual-embeddings.safetensors")
    mapping = result["visual_blocks"]["mapping"][0]
    assert torch.equal(tensors["image_1"], tensors["image_0"][mapping["token_indices"]])


def test_backend_drops_lowest_score_regions_to_fit_context(actual_processor, tmp_path, monkeypatch):
    import json

    from PIL import Image

    from app.region_token_backend import RegionTokenBackend, configure_stop_tokens

    model = tiny_model(real_tokens=True)
    configure_stop_tokens(model, actual_processor.tokenizer)
    backend = RegionTokenBackend(model, actual_processor, {})
    backend.parity_verified = True
    image = Image.new("RGB", (768, 768), "white")
    # 31 full-image regions (~576 tokens each) cannot fit 16384 - 5120 input tokens.
    rows = [
        {
            "id": f"r{i:02d}",
            "detector_label": "person",
            "bbox_pixels": [0, 0, 768, 768],
            "score": i / 100,
        }
        for i in range(31)
    ]
    seen = {}

    def generate(**kwargs):
        seen["length"] = kwargs["input_ids"].shape[1]
        text = "</think>\n" + json.dumps(
            {
                "caption": "Người.",
                "relations": [],
                "objects": [
                    {
                        "id": "r30",
                        "name_vi": "Người",
                        "description_vi": "Người.",
                        "status": "confirmed",
                        "duplicate_of": None,
                    }
                ],
            },
            ensure_ascii=False,
        )
        ids = actual_processor.tokenizer.encode(text, add_special_tokens=False)
        ids.append(actual_processor.tokenizer.eos_token_id)
        return torch.cat([kwargs["input_ids"].cpu(), torch.tensor([ids])], dim=1)

    monkeypatch.setattr(model, "generate", generate)
    import app.region_token_backend as module

    class NoTrace:
        def __init__(self, *args):
            self.calls = [{"elapsed_ms": 0}]
            self.positions = torch.zeros(1)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(module, "PrefillTrace", NoTrace)
    result = backend.caption(image, rows, tmp_path)
    kept = [m["id"] for m in result["visual_blocks"]["mapping"]]
    skipped = [s["id"] for s in result["skipped_regions"]]
    assert seen["length"] + 5120 <= 16384
    assert skipped and len(kept) + len(skipped) == 31
    # Lowest scores are dropped first.
    assert skipped == [f"r{i:02d}" for i in range(len(skipped))]
    assert {o["id"] for o in result["objects"]} == set(kept)
    assert result["repairs"]  # IDs the fixture did not describe are filled as uncertain


def test_stop_tokens_cover_turn_end_missing_from_derived_config(actual_processor):
    """The pinned checkpoint has no generation_config.json; the config-derived EOS is
    <|endoftext|> only, which the chat template never emits at the end of a turn."""
    from transformers import AutoConfig, GenerationConfig

    from app.region_token_backend import configure_stop_tokens

    assets = Path(__file__).parents[1] / "assets/region-token-processor"
    derived = GenerationConfig.from_model_config(AutoConfig.from_pretrained(assets))
    im_end = actual_processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert im_end not in (
        derived.eos_token_id if isinstance(derived.eos_token_id, list) else [derived.eos_token_id]
    )
    model = tiny_model(real_tokens=True)
    stops = configure_stop_tokens(model, actual_processor.tokenizer)
    assert stops[0] == im_end and model.generation_config.eos_token_id == stops
    assert model.generation_config.pad_token_id == stops[1]
