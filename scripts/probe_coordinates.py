"""Probe how the pinned Qwen3.5 checkpoint writes and reads bbox coordinates.

Two directions are measured on synthetic scenes with exact ground truth:

* output: the model locates coloured rectangles. Its numbers are converted under each
  candidate scale (0-1000 relative, pixels of the resized model input, pixels of the
  original image) and compared with the truth by IoU. The best fit is the scale the
  checkpoint actually uses.
* input: a box is written into the prompt in several formats and the model is asked
  which colour is inside it. Accuracy per format shows which notation it understands.
  Chance level is 1 / number of rectangles.

Real photos (--image) get the output direction only: raw numbers, simple range checks
and one overlay per scale, for checking by eye.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from app.checkpoint import QWEN_DIRECTORY  # noqa: E402
from app.storage import save  # noqa: E402

COLORS = {
    "red": (220, 40, 40),
    "green": (30, 160, 60),
    "blue": (40, 80, 220),
    "yellow": (240, 200, 20),
    "purple": (140, 50, 170),
    "orange": (245, 130, 20),
}
# Different aspect ratios and sizes. The large ones are shrunk by the processor, so
# "resized pixels" and "original pixels" give different answers there.
SCENE_SIZES = [(640, 480), (1600, 600), (500, 1400), (1024, 1024), (2400, 1800), (3000, 1000)]
SCALES = ("relative_1000", "resized_pixels", "original_pixels")
INPUT_FORMATS = (
    "json_relative_1000",
    "json_original_pixels",
    "json_resized_pixels",
    "percent",
    "box_tokens_1000",
)
RECTANGLES_PER_SCENE = 4


# --- scenes -----------------------------------------------------------------------


def make_scene(size, seed, count=RECTANGLES_PER_SCENE):
    """White canvas with `count` non-overlapping solid rectangles of distinct colours."""
    width, height = size
    rng = random.Random(seed)
    colors = rng.sample(sorted(COLORS), count)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    shapes = []
    for color in colors:
        for _ in range(500):
            w = int(width * rng.uniform(0.12, 0.25))
            h = int(height * rng.uniform(0.12, 0.25))
            x1 = rng.randint(0, width - w - 1)
            y1 = rng.randint(0, height - h - 1)
            box = [x1, y1, x1 + w, y1 + h]
            gap_x, gap_y = width * 0.03, height * 0.03
            if all(
                box[2] + gap_x < s["box"][0]
                or s["box"][2] + gap_x < box[0]
                or box[3] + gap_y < s["box"][1]
                or s["box"][3] + gap_y < box[1]
                for s in shapes
            ):
                break
        else:
            raise ValueError("Could not place rectangles without overlap")
        draw.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=COLORS[color])
        shapes.append({"color": color, "box": box})
    return image, shapes


# --- coordinate conversions --------------------------------------------------------


def to_pixels(box, scale, original, resized):
    """Interpret model numbers under one candidate scale; return original-image pixels."""
    width, height = original
    if scale == "relative_1000":
        fx, fy = width / 1000, height / 1000
    elif scale == "resized_pixels":
        fx, fy = width / resized[0], height / resized[1]
    elif scale == "original_pixels":
        fx, fy = 1.0, 1.0
    else:
        raise ValueError(f"Unknown scale: {scale}")
    return [box[0] * fx, box[1] * fy, box[2] * fx, box[3] * fy]


def box_text(box, fmt, original, resized):
    """Write a pixel box (original image) in one of the prompt notations under test."""
    width, height = original
    rel = [round(v / (width if i % 2 == 0 else height) * 1000) for i, v in enumerate(box)]
    if fmt == "json_relative_1000":
        return json.dumps({"bbox_2d": rel})
    if fmt == "json_original_pixels":
        return json.dumps({"bbox_2d": [round(v) for v in box]})
    if fmt == "json_resized_pixels":
        scaled = [
            round(v * (resized[0] / width if i % 2 == 0 else resized[1] / height))
            for i, v in enumerate(box)
        ]
        return json.dumps({"bbox_2d": scaled})
    if fmt == "percent":
        # The notation app/grounded_prompt.evidence() computes as bbox_percent.
        percent = [round(v / (width if i % 2 == 0 else height) * 100, 4) for i, v in enumerate(box)]
        return json.dumps(percent) + " (percent of image width and height)"
    if fmt == "box_tokens_1000":
        return f"<|box_start|>({rel[0]},{rel[1]}),({rel[2]},{rel[3]})<|box_end|>"
    raise ValueError(f"Unknown input format: {fmt}")


def iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# --- parsing model output ----------------------------------------------------------


def final_answer(text):
    """Drop a reasoning block if the model produced one."""
    return text.split("</think>", 1)[1] if "</think>" in text else text


def parse_boxes(text):
    """Every {"bbox_2d": [...], "label": ...} object in the answer, tolerant of fences
    and of a truncated final object."""
    found = []
    for chunk in re.findall(r"\{[^{}]*\"bbox_2d\"[^{}]*\}", final_answer(text)):
        try:
            item = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        box = item.get("bbox_2d")
        if (
            isinstance(box, list)
            and len(box) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box)
        ):
            found.append({"bbox_2d": [float(v) for v in box], "label": str(item.get("label", ""))})
    return found


# --- probes ------------------------------------------------------------------------


def output_prompt(categories):
    # Wording of the official Qwen3-VL 2D grounding cookbook.
    return (
        "Locate every instance that belongs to the following categories: "
        f'"{", ".join(categories)}". Report bbox coordinates in JSON format.'
    )


def input_prompt(region, options):
    return (
        f"Look at the region {region} in the image. What is the color of the rectangle "
        f"inside that region? Answer with one word from: {', '.join(options)}."
    )


def score_output(predictions, shapes, original, resized):
    """Mean best IoU per candidate scale, matching predictions to truth by colour word."""
    per_scale = {}
    for scale in SCALES:
        ious = []
        for shape in shapes:
            candidates = [p for p in predictions if shape["color"] in p["label"].lower()]
            ious.append(
                max(
                    (
                        iou(to_pixels(p["bbox_2d"], scale, original, resized), shape["box"])
                        for p in candidates
                    ),
                    default=0.0,
                )
            )
        per_scale[scale] = ious
    return per_scale


def answered_color(answer, options):
    words = set(re.findall(r"[a-z]+", final_answer(answer).lower()))
    named = [c for c in options if c in words]
    return named[0] if len(named) == 1 else None


def run_synthetic(runner, count, seed, directory):
    records = {"output": [], "input": []}
    for index, size in enumerate(SCENE_SIZES[:count]):
        image, shapes = make_scene(size, seed + index)
        image.save(directory / f"scene-{index}.png")
        resized = runner.resized(image)
        colors = [s["color"] for s in shapes]
        raw = runner.ask(image, output_prompt([f"{c} rectangle" for c in colors]))
        predictions = parse_boxes(raw)
        records["output"].append(
            {
                "scene": index,
                "original_size": list(size),
                "resized_size": list(resized),
                "truth": shapes,
                "raw": raw,
                "predictions": predictions,
                "max_value": max((max(p["bbox_2d"]) for p in predictions), default=None),
                "iou": score_output(predictions, shapes, size, resized),
            }
        )
        rng = random.Random(seed + 1000 + index)
        for shape in shapes:
            for fmt in INPUT_FORMATS:
                options = colors[:]
                rng.shuffle(options)
                region = box_text(shape["box"], fmt, size, resized)
                answer = runner.ask(image, input_prompt(region, options))
                records["input"].append(
                    {
                        "scene": index,
                        "format": fmt,
                        "region": region,
                        "truth": shape["color"],
                        "answer": answer,
                        "correct": answered_color(answer, options) == shape["color"],
                    }
                )
    return records


def summarize(records):
    output = {}
    for scale in SCALES:
        values = [v for r in records["output"] for v in r["iou"][scale]]
        output[scale] = {
            "mean_iou": sum(values) / len(values) if values else 0.0,
            "hits_iou_0.5": sum(v >= 0.5 for v in values),
            "boxes": len(values),
        }
    ranked = sorted(SCALES, key=lambda s: output[s]["mean_iou"], reverse=True)
    best, second = output[ranked[0]]["mean_iou"], output[ranked[1]]["mean_iou"]
    if best < 0.3:
        verdict = "undetermined: no scale fits (model may not localize these shapes)"
    elif best - second < 0.05:
        verdict = f"ambiguous between {ranked[0]} and {ranked[1]}"
    else:
        verdict = ranked[0]
    inputs = {}
    for fmt in INPUT_FORMATS:
        rows = [r for r in records["input"] if r["format"] == fmt]
        inputs[fmt] = {
            "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None,
            "questions": len(rows),
        }
    return {
        "output_scale": output,
        "output_verdict": verdict,
        "input_formats": inputs,
        "input_chance": 1 / RECTANGLES_PER_SCENE,
    }


OVERLAY_COLORS = {
    "relative_1000": "red",
    "resized_pixels": "blue",
    "original_pixels": "green",
}


def run_real(runner, paths, categories, directory):
    from app.caption import CaptionSettings, prepare_image
    from app.grounded_scene_images import decode

    rows = []
    for index, path in enumerate(paths):
        url, _ = prepare_image(Path(path).read_bytes(), CaptionSettings(_env_file=None))
        image = decode(url)
        resized = runner.resized(image)
        raw = runner.ask(image, output_prompt(categories))
        predictions = parse_boxes(raw)
        values = [v for p in predictions for v in p["bbox_2d"]]
        xs = [v for p in predictions for v in p["bbox_2d"][0::2]]
        ys = [v for p in predictions for v in p["bbox_2d"][1::2]]
        checks = {
            "max_value": max(values, default=None),
            "fits_0_1000": all(0 <= v <= 1000 for v in values) if values else None,
            "fits_resized_pixels": (
                all(x <= resized[0] for x in xs) and all(y <= resized[1] for y in ys)
                if values
                else None
            ),
            "fits_original_pixels": (
                all(x <= image.width for x in xs) and all(y <= image.height for y in ys)
                if values
                else None
            ),
        }
        overlays = {}
        for scale, color in OVERLAY_COLORS.items():
            canvas = image.copy()
            draw = ImageDraw.Draw(canvas)
            for p in predictions:
                draw.rectangle(
                    to_pixels(p["bbox_2d"], scale, image.size, resized), outline=color, width=4
                )
            name = f"real-{index}-{scale}.png"
            canvas.save(directory / name)
            overlays[scale] = name
        rows.append(
            {
                "image": str(path),
                "original_size": list(image.size),
                "resized_size": list(resized),
                "raw": raw,
                "predictions": predictions,
                "checks": checks,
                "overlays": overlays,
            }
        )
    return rows


# --- model runner ------------------------------------------------------------------


class QwenRunner:
    """One greedy generation per question with the project's processor settings."""

    def __init__(self, backend, thinking):
        self.model, self.processor, self.thinking = backend.model, backend.processor, thinking
        self.max_new_tokens = 4096 if thinking else 1024

    def resized(self, image):
        grid = self.processor.image_processor(images=[image], return_tensors="pt")
        _, h, w = grid["image_grid_thw"][0].tolist()
        patch = self.processor.image_processor.patch_size
        return (w * patch, h * patch)

    def ask(self, image, prompt):
        import torch

        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking
        )
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(
            self.model.device
        )
        self.model.model.rope_deltas = None
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=self.max_new_tokens
            )
        return self.processor.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )


def probe(runner, output, scenes=None, seed=7, images=(), categories=("person",)):
    scenes = len(SCENE_SIZES) if scenes is None else scenes
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    records = run_synthetic(runner, scenes, seed, output)
    summary = summarize(records)
    real = run_real(runner, images, list(categories), output) if images else []
    save(output / "records.json", {"synthetic": records, "real": real})
    save(
        output / "summary.json",
        {
            **summary,
            "real_images": [r["checks"] for r in real],
            "seconds": time.perf_counter() - started,
        },
    )
    return summary, real


def report(summary, real, label):
    print(f"\n== {label}")
    print("Output (model writes boxes) - mean IoU per scale:")
    for scale, row in summary["output_scale"].items():
        print(
            f"  {scale:<16} {row['mean_iou']:.3f}  ({row['hits_iou_0.5']}/{row['boxes']} IoU>=0.5)"
        )
    print(f"  verdict: {summary['output_verdict']}")
    print(f"Input (box written in prompt) - accuracy, chance {summary['input_chance']:.2f}:")
    for fmt, row in summary["input_formats"].items():
        print(f"  {fmt:<22} {row['accuracy']:.2f}  ({row['questions']} questions)")
    for row in real:
        print(f"Real image {row['image']}: {row['checks']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, default=Path("models") / QWEN_DIRECTORY)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    parser.add_argument(
        "--scenes", type=int, default=len(SCENE_SIZES), choices=range(1, len(SCENE_SIZES) + 1)
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--thinking",
        choices=["off", "on", "both"],
        default="off",
        help="Qwen3.5 defaults to non-thinking here; 'both' runs the probe twice",
    )
    parser.add_argument(
        "--image", type=Path, action="append", default=[], help="Real photo (repeatable)"
    )
    parser.add_argument("--categories", default="person", help="Comma-separated, for --image")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists; choose a new directory")
    from app.region_token_backend import load_runtime

    backend = load_runtime(args.model)
    modes = {"off": [False], "on": [True], "both": [False, True]}[args.thinking]
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    for thinking in modes:
        label = "thinking" if thinking else "non-thinking"
        summary, real = probe(
            QwenRunner(backend, thinking),
            args.output / label,
            args.scenes,
            args.seed,
            args.image,
            categories,
        )
        report(summary, real, label)
    print(f"\nDetails: {args.output}/<mode>/records.json, overlays and scene PNGs alongside.")


if __name__ == "__main__":
    main()
