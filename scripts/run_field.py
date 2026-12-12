"""Caption a folder of field photos, one CLI process per image, for score_field.py.

  python scripts/run_field.py --images eval-data/field-20/images --profile v4 \
      --output eval-runs/field-v4
  python scripts/score_field.py score --key eval-data/field-20/answer-key.json \
      --results eval-runs/field-v4 --out eval-runs/field-v4/score.json

Each image runs `python -m app caption` in its own process, so detectors and Qwen
load and unload as in a single run and an 8 GB GPU never holds all three. The
result is written to <output>/<image name>.json and the run archive to
<output>/runs/. runs.jsonl records exit code, wall time and error per image.
Rerunning the command skips images that already have a result; --only picks
images by name (without extension). --detector llmdet_tiny swaps the grounding
checkpoint (app/vision_registry.py); give such a run its own --output.
--detection-from eval-runs/field-v4j reuses that run's detection of each image.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from app.profiles import DEFAULT_PROFILE, PROFILES
from app.vision_registry import GROUNDING_MODELS

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def last_json_line(text):
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise ValueError("no JSON result on stdout")


def caption_one(image, args, runs):
    command = [
        sys.executable,
        "-m",
        "app",
        "caption",
        "--image",
        str(image),
        "--models-root",
        str(args.models_root),
        "--output",
        str(runs),
        "--profile",
        args.profile,
    ]
    if args.detector:
        command += ["--detector", args.detector]
    if args.detection_from:
        previous = json.loads((args.detection_from / f"{image.stem}.json").read_text())
        archived = args.detection_from / "runs" / previous["archive"]["run_id"]
        command += ["--detection", str(archived / "detection" / "response.json")]
    for item in args.set or []:
        command += ["--set", item]
    started = time.perf_counter()
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    row = {
        "image": image.name,
        "profile": args.profile,
        "detector": args.detector,
        "set": args.set,
        "exit": done.returncode,
        "wall_s": round(time.perf_counter() - started, 1),
        "error": None,
    }
    result = None
    if done.returncode == 0:
        try:
            result = last_json_line(done.stdout)
        except ValueError as exc:
            row["error"] = str(exc)
    else:
        row["error"] = (done.stderr or "").strip().splitlines()[-1:] or ["failed"]
        row["error"] = row["error"][0][:400]
    return result, row


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, default=Path("models"))
    parser.add_argument("--profile", choices=sorted(PROFILES), default=DEFAULT_PROFILE)
    parser.add_argument("--detector", choices=GROUNDING_MODELS, help="grounding checkpoint")
    parser.add_argument("--only", nargs="*", help="image names without extension")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE", help="profile override")
    parser.add_argument(
        "--detection-from",
        type=Path,
        help="an earlier run's folder: reuse its detection of each image, so two runs "
        "differ only after detection",
    )
    args = parser.parse_args()
    runs = args.output / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in SUFFIXES)
    if args.only:
        images = [p for p in images if p.stem in set(args.only)]
    for image in images:
        target = args.output / f"{image.stem}.json"
        if target.exists():
            print(f"{image.stem:<16} skip (done)")
            continue
        result, row = caption_one(image, args, runs)
        if result is not None:
            target.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        with (args.output / "runs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{image.stem:<16} exit {row['exit']}  {row['wall_s']} s  {row['error'] or ''}")


if __name__ == "__main__":
    main()
