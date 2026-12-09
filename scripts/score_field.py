"""Answer key for the field photos: draft it from a run, draw it for review, score runs.

The key ("version": 2) is in the v4 schema; its format is in evaluation/field_v4.py.
Drafts come from v4 results; archived v3 results can still be scored, on detection
only (their labels mapped to v4 classes).

  python scripts/score_field.py draft --results eval-runs/field-v4 \
      --key eval-data/field-20/answer-key.json
  python scripts/score_field.py draw --key eval-data/field-20/answer-key.json \
      --images eval-data/field-20/images --out eval-runs/answer-key-overlays
  python scripts/score_field.py score --key eval-data/field-20/answer-key.json \
      --results eval-runs/field-v4 --out eval-runs/field-v4/score.json

`--results` is a folder of <image name>.json, each a pipeline result or a
{"status": ..., "result": ...} response.
"""

import argparse
import json
import sys
from pathlib import Path

from evaluation import field_v4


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


def cmd_draft(args):
    key_path = Path(args.key)
    key = json.loads(key_path.read_text(encoding="utf-8")) if key_path.exists() else None
    added = []
    for name, path in results_in(args.results).items():
        result = load_result(path)
        if result is None:
            continue
        if result.get("result_layout") != "v4":
            raise SystemExit(f"{name}: only v4 results can be drafted into a key")
        if key is None:
            key = {"version": 2, "images": {}}
        if key.get("version") != 2:
            raise SystemExit(f"{args.key} is not a version 2 (v4) key")
        if name in key["images"]:
            continue  # never overwrite an entry someone may have reviewed
        key["images"][name] = field_v4.draft(result, str(path), f"{name}{args.suffix}")
        added.append(name)
    key = key or {"version": 2, "images": {}}
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"added {len(added)} draft images: {', '.join(added) or '-'}")


COLOURS = {"objects": "#ff3030", "text_regions": "#ffd600", "traces": "#ff9100"}


def short_attributes(obj):
    """'jacket/black, long_pants/blue, helmet' for the review panel."""
    parts = []
    for field, value in (obj.get("attributes") or {}).items():
        if isinstance(value, dict):
            parts.append("/".join(str(v) for v in value.values() if v))
        elif value not in (None, "unknown"):
            parts.append(f"{field}={value}")
    if obj.get("legibility"):
        parts.append(f"legibility={obj['legibility']}")
    return ", ".join(parts)


def wrap(draw, text, font, width):
    """Lines of `text` no wider than `width` pixels, split at spaces."""
    lines, line = [], ""
    for word in text.split(" "):
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return [*lines, line] if line else lines


def cmd_draw(args):
    """Each photo with the key's boxes, and beside it a panel listing every entry
    (id, class, attributes) so the JSON can be corrected while looking at both."""
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    raw = json.loads(Path(args.key).read_text(encoding="utf-8"))
    key = field_v4.check_key(raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    for name, image in key["images"].items():
        source = Path(args.images) / image["file"]
        if not source.exists():
            print(f"{name}: missing {source}", file=sys.stderr)
            continue
        with Image.open(source) as opened:
            picture = ImageOps.exif_transpose(opened).convert("RGB")
        scale = min(1.0, args.width / picture.width)
        picture = picture.resize((round(picture.width * scale), round(picture.height * scale)))
        rows = [(list_name, obj) for list_name in COLOURS for obj in image.get(list_name, [])]
        panel_height = 80 + 46 * (len(rows) + 4)
        canvas = Image.new(
            "RGB", (picture.width + args.panel, max(picture.height, panel_height)), "white"
        )
        canvas.paste(picture, (0, 0))
        draw = ImageDraw.Draw(canvas)
        for list_name, obj in rows:
            box = [v * scale for v in obj["bbox"]]
            shown = "#888888" if obj.get("crowd") else COLOURS[list_name]
            draw.rectangle(box, outline=shown, width=3)
            tag = obj["id"]
            left, top, right, bottom = draw.textbbox((box[0], box[1]), tag, font=font)
            draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=shown)
            draw.text((box[0], box[1]), tag, fill="black", font=font)
        x, y = picture.width + 12, 10
        state = "reviewed" if image.get("reviewed") else "DRAFT"
        draw.text((x, y), f"{name} [{state}]", fill="black", font=font)
        y += 28
        scene = image.get("scene") or {}
        line = ", ".join(f"{k}={v}" for k, v in scene.items())
        for part in wrap(draw, line, small, args.panel - 24):
            draw.text((x, y), part, fill="#444444", font=small)
            y += 20
        y += 8
        for list_name, obj in rows:
            text = f"{obj['id']}  {obj['class']}"
            extra = short_attributes(obj)
            draw.rectangle((x, y + 3, x + 12, y + 15), fill=COLOURS[list_name])
            full = text + (f"  ({extra})" if extra else "")
            for part in wrap(draw, full, small, args.panel - 40):
                draw.text((x + 18, y), part, fill="black", font=small)
                y += 20
            y += 4
        canvas.save(out / f"{name}.jpg", quality=90)
    print(f"wrote {out}")


def cmd_score(args):
    raw = json.loads(Path(args.key).read_text(encoding="utf-8"))
    return score_v4(args, field_v4.check_key(raw))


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
    draw.add_argument("--panel", type=int, default=620, help="width of the list beside the photo")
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
