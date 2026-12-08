"""Evaluate caption systems on an annotated image set.

    # 1. A seeded COCO val2017 sample (downloads annotations once, then each image)
    python scripts/evaluate.py prepare-coco --output eval-data/coco-200 --count 200

    # 2. Run systems (GPU; resumable: rerun the same command after an interruption)
    python scripts/evaluate.py run --dataset eval-data/coco-200 --system baseline \
        --output eval-runs/baseline
    python scripts/evaluate.py run --dataset eval-data/coco-200 --system pipeline \
        --profile v2 --output eval-runs/v2
    python scripts/evaluate.py run --dataset eval-data/coco-200 --system pipeline \
        --profile v1 --output eval-runs/v1
    # Detector only, Grounding DINO vs LLMDet behind the same profile (boxes, no Qwen)
    python scripts/evaluate.py run --dataset eval-data/coco-200 --system detector \
        --profile v3 --output eval-runs/det-dino
    python scripts/evaluate.py run --dataset eval-data/coco-200 --system detector \
        --profile v3 --detector llmdet_tiny --output eval-runs/det-llmdet-tiny

    # 3. Score and compare (CPU)
    python scripts/evaluate.py score --dataset eval-data/coco-200 \
        eval-runs/baseline eval-runs/v1 eval-runs/v2
    python scripts/evaluate.py score --dataset eval-data/coco-200 \
        eval-runs/det-dino eval-runs/det-llmdet-tiny
"""

import argparse
from pathlib import Path

from app.checkpoint import QWEN_DIRECTORY
from app.profiles import DEFAULT_PROFILE, PROFILES
from app.storage import save
from app.vision_registry import GROUNDING_MODELS
from evaluation import dataset as datasets
from evaluation.metrics import score_image, summarize
from evaluation.systems import SYSTEMS, load_predictions, write_config

DEFAULT_MODEL = QWEN_DIRECTORY


def score_run(data, directory):
    predictions = load_predictions(directory)
    by_id = {p["image_id"]: p for p in predictions}
    images = [i for i in data["images"] if i["id"] in by_id]
    rows = [score_image(image, by_id[image["id"]]) for image in images]
    summary = summarize(rows, [by_id[i["id"]] for i in images])
    summary["coverage_of_dataset"] = len(images) / len(data["images"])
    save(Path(directory) / "scores.json", {"summary": summary, "images": rows})
    return summary


def fmt(value, percent=True):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value * 100:.1f}%" if percent else f"{value:,.0f}"
    return str(value)


def table(summaries):
    """Markdown comparison; lower is better for CHAIR, higher for the rest."""
    lines = [
        ("Ảnh chạy xong", lambda s: f"{s['ok']}/{s['images']}"),
        ("Lỗi", lambda s: ", ".join(f"{k}: {v}" for k, v in s["errors"].items()) or "-"),
        ("Độ trễ p50 (ms)", lambda s: fmt(s["latency_ms"]["p50"], False)),
        ("Độ trễ p90 (ms)", lambda s: fmt(s["latency_ms"]["p90"], False)),
        ("Caption: CHAIR_i ↓", lambda s: fmt(s.get("caption", {}).get("chair_i"))),
        ("Caption: CHAIR_s ↓", lambda s: fmt(s.get("caption", {}).get("chair_s"))),
        ("Caption: phủ lớp có trong ảnh ↑", lambda s: fmt(s.get("caption", {}).get("coverage"))),
        (
            "Caption: phủ lớp nổi bật ↑",
            lambda s: fmt(s.get("caption", {}).get("coverage_salient")),
        ),
        (
            "Detection: vật ngoài từ vựng",
            lambda s: fmt(s.get("detection", {}).get("out_of_vocabulary_share")),
        ),
        (
            "Detection: recall (trong từ vựng) ↑",
            lambda s: fmt(s.get("detection", {}).get("in_vocabulary", {}).get("recall")),
        ),
        *[
            (
                f"Detection: recall {size} ↑",
                lambda s, size=size: fmt(
                    s.get("detection", {}).get("by_size", {}).get(size, {}).get("recall")
                ),
            )
            for size in ("small", "medium", "large")
        ],
        ("Detection: precision ↑", lambda s: fmt(s.get("detection", {}).get("precision"))),
        (
            "Kiểm chứng: giữ box đúng ↑",
            lambda s: fmt(s.get("verification", {}).get("kept_true_boxes")),
        ),
        (
            "Kiểm chứng: loại box sai ↑",
            lambda s: fmt(s.get("verification", {}).get("dropped_wrong_boxes")),
        ),
    ]
    names = list(summaries)
    out = ["| Chỉ số | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for label, cell in lines:
        out.append(f"| {label} | " + " | ".join(cell(summaries[n]) for n in names) + " |")
    return "\n".join(out)


def make_system(args):
    from evaluation.systems import BaselineCaptioner, PipelineRunner

    if args.system == "baseline":
        from app.region_token_backend import load_runtime

        return BaselineCaptioner(
            load_runtime(args.models_root / args.model), thinking=args.thinking
        )
    return PipelineRunner(
        args.models_root,
        detect_only=args.system == "detector",
        profile=args.profile,
        overrides={"detector": args.detector},
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-coco", help="Sample COCO val2017 into a dataset")
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--count", type=int, default=200)
    prepare.add_argument("--seed", type=int, default=0)
    prepare.add_argument("--annotations", type=Path, help="Local COCO annotations directory")
    prepare.add_argument("--images", type=Path, help="Local val2017 image directory")

    run = commands.add_parser("run", help="Run one system over a dataset")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--system", choices=SYSTEMS, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--models-root", type=Path, default=Path("models"))
    run.add_argument("--model", default=DEFAULT_MODEL, help="Qwen directory, baseline only")
    run.add_argument("--thinking", action="store_true", help="Baseline only")
    run.add_argument(
        "--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE, help="pipeline/detector"
    )
    run.add_argument(
        "--detector",
        choices=GROUNDING_MODELS,
        help="pipeline/detector: grounding checkpoint (default: the profile's)",
    )
    run.add_argument("--limit", type=int, help="Only the first N images")

    score = commands.add_parser("score", help="Score runs and print a comparison")
    score.add_argument("--dataset", type=Path, required=True)
    score.add_argument("runs", type=Path, nargs="+")

    args = parser.parse_args()
    if args.command == "prepare-coco":
        data = datasets.prepare_coco(
            args.output, args.count, args.seed, args.annotations, args.images
        )
        objects = sum(len(i["objects"]) for i in data["images"])
        print(f"{len(data['images'])} images, {objects} annotated objects -> {args.output}")
    elif args.command == "run":
        data = datasets.load(args.dataset)
        # A detector key only when one was chosen: runs started before the option resume.
        extra = {"detector": args.detector} if args.detector else {}
        write_config(
            args.output,
            dataset=data["name"],
            system=args.system,
            model=args.model if args.system == "baseline" else None,
            thinking=args.thinking if args.system == "baseline" else None,
            profile=None if args.system == "baseline" else args.profile,
            **extra,
        )
        from evaluation.systems import run as run_system

        def report(row):
            print(row["image_id"], row["status"], row.get("error", ""), flush=True)

        run_system(make_system(args), data, args.output, args.limit, report)
        print(f"Predictions: {args.output / 'predictions.jsonl'}")
    else:
        data = datasets.load(args.dataset)
        summaries = {run.name: score_run(data, run) for run in args.runs}
        report = table(summaries)
        print(report)
        for run in args.runs:
            print(f"Details: {run / 'scores.json'}")


if __name__ == "__main__":
    main()
