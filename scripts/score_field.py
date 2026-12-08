"""Answer key for the field photos: draft it from a run, draw it for review, score runs.

A key with "version": 2 is in the v4 schema (evaluation/field_v4.py) and is drafted
from v4 results; version 1 is the earlier v3 key (evaluation/field.py). Drafting
from v4 results into a new file makes a version 2 key.

  python scripts/score_field.py draft --results eval-runs/field-iter3-final \
      --key eval-data/field-20/answer-key.json
  python scripts/score_field.py draw --key eval-data/field-20/answer-key.json \
      --images eval-data/field-20/images --out eval-runs/answer-key-overlays
  python scripts/score_field.py score --key eval-data/field-20/answer-key.json \
      --results eval-runs/field-iter3-final --out eval-runs/field-iter3-final/score.json

`--results` is a folder of <image name>.json, each a pipeline result or a
{"status": ..., "result": ...} response. The key format is in evaluation/field.py.
"""

import argparse
import json
import sys
from pathlib import Path

from evaluation import field, field_v4


def load_result(path):
    body = json.loads(path.read_text(encoding="utf-8"))
    if "result" in body and "status" in body:
        return body["result"] if body["status"] == "ok" else None
    return body


def results_in(folder):
    return {
        p.stem: p
        for p in sorted(Path(folder).glob("*.json"))
        if p.stem not in ("sample", "score", "credits")
    }


def module_for(key):
    return field_v4 if key.get("version") == 2 else field


def cmd_draft(args):
    key_path = Path(args.key)
    key = json.loads(key_path.read_text(encoding="utf-8")) if key_path.exists() else None
    added = []
    for name, path in results_in(args.results).items():
        result = load_result(path)
        if result is None:
            continue
        version = 2 if result.get("result_layout") == "v4" else 1
        if key is None:
            key = {"version": version, "images": {}}
        if key["version"] != version:
            raise SystemExit(f"{name}: a version {version} result cannot go into this key")
        if name in key["images"]:
            continue  # never overwrite an entry someone may have reviewed
        key["images"][name] = module_for(key).draft(result, str(path), f"{name}{args.suffix}")
        added.append(name)
    key = key or {"version": 2, "images": {}}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"added {len(added)} draft images: {', '.join(added) or '-'}")


def cmd_draw(args):
    from PIL import Image, ImageDraw, ImageOps

    raw = json.loads(Path(args.key).read_text(encoding="utf-8"))
    key = module_for(raw).check_key(raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, image in key["images"].items():
        source = Path(args.images) / image["file"]
        if not source.exists():
            print(f"{name}: missing {source}", file=sys.stderr)
            continue
        with Image.open(source) as raw:
            picture = ImageOps.exif_transpose(raw).convert("RGB")
        scale = min(1.0, args.width / picture.width)
        picture = picture.resize((round(picture.width * scale), round(picture.height * scale)))
        draw = ImageDraw.Draw(picture)
        colours = {"objects": "#ff3030", "text_regions": "#ffd600", "traces": "#ff9100"}
        for list_name, colour in colours.items():
            for obj in image.get(list_name, []):
                box = [v * scale for v in obj["bbox"]]
                shown = "#888888" if obj.get("crowd") else colour
                draw.rectangle(box, outline=shown, width=3)
                name_of = obj.get("label") or obj.get("class")
                draw.text((box[0] + 3, box[1] + 2), f"{obj['id']} {name_of}", fill=shown)
        state = "reviewed" if image.get("reviewed") else "DRAFT"
        draw.text((6, 6), f"{name} [{state}]", fill="#ffff00")
        picture.save(out / f"{name}.jpg", quality=90)
    print(f"wrote {out}")


def cmd_score(args):
    raw = json.loads(Path(args.key).read_text(encoding="utf-8"))
    if raw.get("version") == 2:
        return score_v4(args, field_v4.check_key(raw))
    key = field.check_key(raw)
    results = results_in(args.results)
    rows, skipped = [], {}
    for name, image in key["images"].items():
        if not image.get("reviewed") and not args.allow_draft:
            skipped[name] = "not reviewed"
            continue
        if name not in results:
            skipped[name] = "no result"
            continue
        result = load_result(results[name])
        if result is None:
            skipped[name] = "run failed"
            continue
        row = field.score_image(result, image, args.threshold)
        row["image"] = name
        rows.append(row)
        counts = {}
        for o in row["objects"]:
            counts[o["outcome"]] = counts.get(o["outcome"], 0) + 1
        print(
            f"{name:<16} accepted {len(row['objects']):>2}  "
            + "  ".join(f"{k} {v}" for k, v in sorted(counts.items()))
            + f"  missed {len(row['missed'])}/{row['truths']}"
        )
    report = {
        "key": args.key,
        "results": args.results,
        "threshold": args.threshold,
        "summary": field.summarize(rows),
        "skipped": skipped,
        "images": rows,
    }
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
    if skipped:
        print(f"skipped: {skipped}", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
        )


def score_v4(args, key):
    results = results_in(args.results)
    rows, skipped = [], {}
    for name, image in key["images"].items():
        if not image.get("reviewed") and not args.allow_draft:
            skipped[name] = "not reviewed"
            continue
        if name not in results:
            skipped[name] = "no result"
            continue
        result = load_result(results[name])
        if result is None:
            skipped[name] = "run failed"
            continue
        row = field_v4.score_image(result, image, args.threshold)
        row["image"] = name
        rows.append(row)
        parts = []
        for list_name, part in row["lists"].items():
            correct = sum(p["outcome"] == "correct" for p in part["predictions"])
            parts.append(f"{list_name} {correct}/{len(part['predictions'])}/{part['truths']}")
        print(f"{name:<16} " + "  ".join(parts) + "  (correct/predicted/truths)")
    report = {
        "key": args.key,
        "results": args.results,
        "threshold": args.threshold,
        "summary": field_v4.summarize(rows),
        "skipped": skipped,
        "images": rows,
    }
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))
    if skipped:
        print(f"skipped: {skipped}", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    draft = sub.add_parser("draft", help="add unreviewed entries for images missing from the key")
    draft.add_argument("--results", required=True)
    draft.add_argument("--key", required=True)
    draft.add_argument("--suffix", default=".jpg", help="image file extension")
    draft.set_defaults(run=cmd_draft)
    draw = sub.add_parser("draw", help="draw the key's boxes on the photos for review")
    draw.add_argument("--key", required=True)
    draw.add_argument("--images", required=True)
    draw.add_argument("--out", required=True)
    draw.add_argument("--width", type=int, default=1400)
    draw.set_defaults(run=cmd_draw)
    score = sub.add_parser("score", help="score a folder of results against the key")
    score.add_argument("--key", required=True)
    score.add_argument("--results", required=True)
    score.add_argument("--out")
    score.add_argument("--threshold", type=float, default=0.5)
    score.add_argument("--allow-draft", action="store_true", help="also score unreviewed images")
    score.set_defaults(run=cmd_score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
