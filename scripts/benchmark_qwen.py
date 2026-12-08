"""G0 of docs/plans/v4-plan.md: latency and VRAM of the pinned Qwen on the target GPU.

    python scripts/benchmark_qwen.py --images eval-data/field-20/images \
        --output eval-runs/g0-benchmark [--limit 5] [--with-detectors]

For each image it times the three kinds of call v4 makes:

  score     one forward scoring 8 answer letters (overview 256 tokens + crop 256)
  write40   a 40-token greedy answer on the same pictures (one object's JSON)
  ground    a grounding answer on the overview (576 tokens), up to 512 new tokens

and reports the median and max of each, plus peak VRAM (with the detectors loaded too
when --with-detectors). The grounding answers are saved, so the coordinate scale can be
checked on real images next to scripts/probe_coordinates.py.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageOps  # noqa: E402

from app.checkpoint import QWEN_DIRECTORY  # noqa: E402
from app.storage import save  # noqa: E402

SYSTEM = "Bạn nhìn ảnh và trả lời ngắn gọn, chính xác, chỉ bằng tiếng Việt."
SCORE_QUESTION = "Vật nằm giữa ảnh phóng to là gì? Chọn một đáp án:\n" + "\n".join(
    f"{letter}. {text}"
    for letter, text in zip(
        "ABCDEFGH",
        ("người", "xe máy", "ô tô", "ba lô", "điện thoại", "giấy tờ", "nền", "vật khác"),
        strict=True,
    )
)
GROUND_PROMPT = (
    "Locate every person and every vehicle in the image. Output only a JSON array. "
    'Each item: {"bbox_2d": [x1, y1, x2, y2], "label": "person" or "vehicle"}. '
    "If there is none, output []."
)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def center_crop(image, fraction=0.4):
    w, h = image.size
    cw, ch = int(w * fraction), int(h * fraction)
    left, top = (w - cw) // 2, (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


def summary(values):
    return {
        "n": len(values),
        "median_ms": round(statistics.median(values), 1),
        "max_ms": round(max(values), 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    parser.add_argument("--models-root", type=Path, default=Path("models"))
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=3, help="Scoring forwards per image")
    parser.add_argument("--with-detectors", action="store_true")
    args = parser.parse_args()

    import torch

    from app.region_token_backend import load_runtime
    from app.staged import sized

    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    detector = None
    if args.with_detectors:
        from app.detection import DetectionBackend

        detector = DetectionBackend(args.models_root)
        detector.load()
    started = time.perf_counter()
    backend = load_runtime(args.models_root / QWEN_DIRECTORY)
    load_ms = (time.perf_counter() - started) * 1000
    letters = list("ABCDEFGH")

    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in EXTENSIONS)
    timings = {"score": [], "write40": [], "ground": []}
    records = []
    for path in paths[: args.limit]:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        pictures = [
            "Ảnh toàn cảnh:",
            sized(image, 256),
            "Phóng to giữa ảnh:",
            sized(center_crop(image), 256, min_tokens=64),
        ]
        record = {"image": path.name, "size": list(image.size)}
        for _ in range(args.repeat):
            t = time.perf_counter()
            scored = backend.letter_probabilities([*pictures, SCORE_QUESTION], letters, SYSTEM)
            timings["score"].append((time.perf_counter() - t) * 1000)
        record["score_prompt_tokens"] = scored["prompt_tokens"]
        written = backend.write(
            [*pictures, "Tả vật nằm giữa ảnh phóng to trong một câu."], SYSTEM, 40
        )
        timings["write40"].append(written["ms"])
        record["write40"] = {k: written[k] for k in ("text", "tokens", "prompt_tokens", "ms")}
        overview = sized(image, 576)
        grounded = backend.write([overview, GROUND_PROMPT], SYSTEM, 512)
        timings["ground"].append(grounded["ms"])
        record["ground"] = {k: grounded[k] for k in ("text", "tokens", "prompt_tokens", "ms")}
        record["ground"]["overview_size"] = list(overview.size)
        records.append(record)
        print(path.name, {k: round(v[-1]) for k, v in timings.items()}, flush=True)

    result = {
        "model": QWEN_DIRECTORY,
        "device": torch.cuda.get_device_name(),
        "with_detectors": args.with_detectors,
        "load_ms": round(load_ms, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "timings": {k: summary(v) for k, v in timings.items() if v},
    }
    save(args.output / "summary.json", result)
    save(args.output / "records.json", records)
    print(result)
    if detector is not None:
        detector.close()


if __name__ == "__main__":
    main()
