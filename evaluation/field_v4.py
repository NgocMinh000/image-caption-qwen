"""Score v4 results on the field photos against an answer key in the v4 schema (G6).

The key (version 2) mirrors the v4 output, by hand:

{
  "version": 2,
  "images": {
    "busstop-2": {
      "file": "busstop-2.jpg",
      "reviewed": true,
      "scene": {"image_type": "cctv", "indoor_outdoor": "outdoor", "infrared": "no"},
      "objects": [
        {"id": "g1", "class": "person", "bbox": [x1, y1, x2, y2],
         "attributes": {"pose": "standing", "upper": {"type": "jacket",
                        "color": "black"}, "mask": "no"}},
        {"id": "g2", "class": "person", "bbox": [...], "crowd": true}
      ],
      "text_regions": [{"id": "t1", "class": "license_plate", "bbox": [...],
                        "legibility": "blurry"}],
      "traces": [{"id": "s1", "class": "smoke", "bbox": [...],
                  "attributes": {"color": "gray"}}],
      "caption_false_vi": ["dao"]
    }
  }
}

- bbox: pixels of the EXIF-oriented image, the frame of the pipeline's boxes.
- Scene and attribute fields left out of the key are not scored; a value the key
  gives is scored against the model's, where "unknown" from the model is an
  abstention: accuracy counts answered values only, coverage says how many were
  answered.
- crowd: a box over people or things too small to tell apart; predictions on it are
  neither right nor wrong and it is not counted for recall.
- Matching (per list): greedy by the model's class probability; IoU >= threshold with
  an unmatched truth of the same class is correct, with one of another class of the
  same group wrong_class, of another group wrong_group; otherwise spurious. Only
  confirmed predictions count for precision; uncertain ones are reported apart.

A v3 result scores on detection only: its verified labels map to v4 classes
(app/geometry.class_of), so the v3 baseline sits in the same table.
"""

from app.geometry import class_of
from app.schema import (
    CLASS_GROUP,
    CLASSES,
    GROUP_FIELDS,
    NESTED,
    SCENE_FIELDS,
    UNKNOWN,
    options,
)
from app.vision_results import iou

LISTS = ("objects", "text_regions", "traces")
LIST_OF_GROUP = {"text_region": "text_regions", "trace": "traces"}
VALUES = {
    field: set(values) for fields in GROUP_FIELDS.values() for field, values in fields.items()
}
VALUES["legibility"] |= {"too_small"}


class AnswerKeyError(ValueError):
    pass


def flat(attributes):
    """Person clothes {"upper": {"type", "color"}} as upper_type / upper_color."""
    out = {}
    for field, value in (attributes or {}).items():
        if field in NESTED and isinstance(value, dict):
            type_field, color_field = NESTED[field]
            out[type_field], out[color_field] = value.get("type"), value.get("color")
        else:
            out[field] = value
    return out


def check_key(key):
    """Raise AnswerKeyError on unknown classes, misplaced lists, bad values or boxes."""
    if key.get("version") != 2:
        raise AnswerKeyError("v4 answer keys have version 2")
    for name, image in key["images"].items():
        for field, value in (image.get("scene") or {}).items():
            if field not in SCENE_FIELDS or value not in (*options(SCENE_FIELDS[field]), None):
                raise AnswerKeyError(f"{name}: scene {field}={value!r}")
        ids = set()
        for list_name in LISTS:
            for obj in image.get(list_name, []):
                where = f"{name}/{obj.get('id')}"
                if obj.get("class") not in CLASSES:
                    raise AnswerKeyError(f"{where}: {obj.get('class')!r} is not a v4 class")
                wanted = LIST_OF_GROUP.get(CLASS_GROUP[obj["class"]], "objects")
                if wanted != list_name:
                    raise AnswerKeyError(f"{where}: {obj['class']} belongs in {wanted}")
                x1, y1, x2, y2 = obj["bbox"]
                if not (x2 > x1 and y2 > y1):
                    raise AnswerKeyError(f"{where}: empty bbox {obj['bbox']}")
                if obj["id"] in ids:
                    raise AnswerKeyError(f"{where}: repeated ID")
                ids.add(obj["id"])
                given = flat(obj.get("attributes"))
                if "legibility" in obj:
                    given["legibility"] = obj["legibility"]
                for field, value in given.items():
                    if value is None:
                        continue
                    if field not in VALUES or (value not in VALUES[field] and value != UNKNOWN):
                        raise AnswerKeyError(f"{where}: attribute {field}={value!r}")
    return key


# --- predictions --------------------------------------------------------------------
# Classes the scope dropped or merged on 09/12/2026, so runs made before still score
# against the current key: None drops the prediction.
RETIRED = {"window": None, "place_info": "sign", "product_label": "document_text"}


def predictions(result):
    """{list name: [prediction]} with class, group, bbox, status, p and flat attributes."""
    out = {name: [] for name in LISTS}
    if result.get("result_layout") == "v4":
        for list_name in LISTS:
            for obj in result.get(list_name, []):
                cls = RETIRED.get(obj["class"], obj["class"])
                if cls is None:
                    continue
                out[list_name].append(
                    {
                        "id": obj["id"],
                        "class": cls,
                        "group": obj["group"],
                        "bbox": obj["bbox"],
                        "status": obj["status"],
                        "p": obj.get("class_p") or 0.0,
                        "attributes": flat(obj.get("attributes")),
                        "source": obj.get("source", "detector"),
                        "label": obj.get("label"),
                        "score": obj.get("score"),
                        "score_source": obj.get("score_source"),
                    }
                )
        return out
    # v3: verified labels mapped to v4 classes; attributes are not comparable
    for obj in result.get("objects", []):
        label = obj.get("verified_label") or obj.get("label")
        cls = class_of(label)
        if cls is None or obj.get("status") not in ("confirmed", "corrected", "uncertain"):
            continue
        status = "uncertain" if obj["status"] == "uncertain" else "confirmed"
        group = CLASS_GROUP[cls]
        out[LIST_OF_GROUP.get(group, "objects")].append(
            {
                "id": obj["id"],
                "class": cls,
                "group": group,
                "bbox": obj["bbox_2d"],
                "status": status,
                "p": (obj.get("verification") or {}).get("p") or obj.get("score") or 0.0,
                "attributes": {},
            }
        )
    return out


def match(preds, truths, threshold):
    """[{"outcome", "truth"}] per prediction, greedy by probability (module docstring)."""
    order = sorted(range(len(preds)), key=lambda i: -preds[i]["p"])
    taken, outcomes = set(), [None] * len(preds)
    for i in order:
        pred = preds[i]
        hits = sorted(
            (
                (iou(pred["bbox"], t["bbox"]), t)
                for t in truths
                if iou(pred["bbox"], t["bbox"]) >= threshold
            ),
            key=lambda pair: -pair[0],
        )
        same = [t for _, t in hits if not t.get("crowd") and t["class"] == pred["class"]]
        free = [t for t in same if t["id"] not in taken]
        if free:
            taken.add(free[0]["id"])
            outcomes[i] = {"outcome": "correct", "truth": free[0]["id"]}
        elif same:
            outcomes[i] = {"outcome": "duplicate", "truth": same[0]["id"]}
        elif any(t.get("crowd") for _, t in hits):
            outcomes[i] = {"outcome": "ignored", "truth": None}
        elif hits:
            truth = next(t for _, t in hits if not t.get("crowd"))
            same_group = CLASS_GROUP[truth["class"]] == pred["group"]
            outcome = "wrong_class" if same_group else "wrong_group"
            outcomes[i] = {"outcome": outcome, "truth": truth["id"]}
        else:
            outcomes[i] = {"outcome": "spurious", "truth": None}
    return outcomes


def attribute_rows(pred, truth):
    """[(field, truth value, predicted value)] for the fields the key gives."""
    given = flat(truth.get("attributes"))
    if "legibility" in truth:
        given["legibility"] = truth["legibility"]
    return [
        (field, value, pred["attributes"].get(field))
        for field, value in given.items()
        if value not in (None, UNKNOWN)
    ]


def why_missed(truth, result, preds, threshold):
    """What became of a truth no confirmed prediction found: the best-overlapping box
    the pipeline had (an uncertain object, a rejected or unchecked candidate)."""
    boxes = [(p["bbox"], f"uncertain:{p['class']}") for p in preds if p["status"] == "uncertain"]
    for c in result.get("candidates", []):
        boxes.append((c["bbox"], f"{c['status']}:{c.get('reason') or c.get('class')}"))
    best = max(((iou(b, truth["bbox"]), why) for b, why in boxes), default=(0.0, None))
    return best[1] if best[0] >= threshold else "not_detected"


def score_image(result, image, threshold=0.5, keep=None):
    """`keep(prediction)`: a filter on confirmed predictions, for threshold sweeps."""
    preds = predictions(result)
    row = {"lists": {}, "attributes": [], "scene": []}
    for list_name in LISTS:
        truths = image.get(list_name, [])
        confirmed = [
            p for p in preds[list_name] if p["status"] == "confirmed" and (keep is None or keep(p))
        ]
        uncertain = [p for p in preds[list_name] if p["status"] == "uncertain"]
        outcomes = match(confirmed, truths, threshold)
        by_id = {t["id"]: t for t in truths}
        found = {o["truth"] for o in outcomes if o["outcome"] == "correct"}
        countable = [t for t in truths if not t.get("crowd")]
        row["lists"][list_name] = {
            "predictions": [
                {
                    "id": p["id"],
                    "class": p["class"],
                    "source": p.get("source"),
                    "label": p.get("label"),
                    "truth_class": by_id[o["truth"]]["class"] if o["truth"] else None,
                    **o,
                }
                for p, o in zip(confirmed, outcomes, strict=True)
            ],
            "uncertain": [
                {"id": p["id"], "class": p["class"], **o}
                for p, o in zip(uncertain, match(uncertain, truths, threshold), strict=True)
            ],
            "truths": len(countable),
            "missed": [
                {
                    "id": t["id"],
                    "class": t["class"],
                    "why": why_missed(t, result, preds[list_name], threshold),
                }
                for t in countable
                if t["id"] not in found
            ],
        }
        for pred, outcome in zip(confirmed, outcomes, strict=True):
            if outcome["outcome"] == "correct":
                for field, truth, said in attribute_rows(pred, by_id[outcome["truth"]]):
                    row["attributes"].append(
                        {"field": field, "truth": truth, "predicted": said, "list": list_name}
                    )
    scene = result.get("scene") or {}
    for field, truth in (image.get("scene") or {}).items():
        if truth not in (None, UNKNOWN):
            row["scene"].append({"field": field, "truth": truth, "predicted": scene.get(field)})
    caption = (result.get("caption") or "").lower()
    row["caption_false"] = [p for p in image.get("caption_false_vi", []) if p.lower() in caption]
    row["total_ms"] = result.get("total_ms")
    return row


def ratio(a, b):
    return round(a / b, 4) if b else None


def answered(value):
    return value not in (None, UNKNOWN)


def value_table(entries):
    """{field: {n, answered, correct, coverage, accuracy}} from field/truth/predicted rows."""
    table = {}
    for entry in entries:
        cell = table.setdefault(entry["field"], {"n": 0, "answered": 0, "correct": 0})
        cell["n"] += 1
        if answered(entry["predicted"]):
            cell["answered"] += 1
            cell["correct"] += entry["predicted"] == entry["truth"]
    for cell in table.values():
        cell["coverage"] = ratio(cell["answered"], cell["n"])
        cell["accuracy"] = ratio(cell["correct"], cell["answered"])
    return dict(sorted(table.items()))


def counted(keys):
    """{key: n}, most frequent first."""
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def summarize(rows):
    summary = {"images": len(rows), "lists": {}}
    for list_name in LISTS:
        outcomes, truths, found, per_class = {}, 0, 0, {}
        for row in rows:
            part = row["lists"][list_name]
            truths += part["truths"]
            for p in part["predictions"]:
                outcomes[p["outcome"]] = outcomes.get(p["outcome"], 0) + 1
                cell = per_class.setdefault(p["class"], {"predicted": 0, "correct": 0, "truths": 0})
                cell["predicted"] += 1
                cell["correct"] += p["outcome"] == "correct"
            found += sum(p["outcome"] == "correct" for p in part["predictions"])
            for missed in part["missed"]:
                per_class.setdefault(missed["class"], {"predicted": 0, "correct": 0, "truths": 0})
            for cls in [p["class"] for p in part["predictions"] if p["outcome"] == "correct"] + [
                m["class"] for m in part["missed"]
            ]:
                per_class[cls]["truths"] += 1
        judged = sum(n for k, n in outcomes.items() if k != "ignored")
        preds = [p for row in rows for p in row["lists"][list_name]["predictions"]]
        by_source = {}
        for p in preds:
            if p["outcome"] == "ignored":
                continue
            cell = by_source.setdefault(p.get("source") or "?", {"predicted": 0, "correct": 0})
            cell["predicted"] += 1
            cell["correct"] += p["outcome"] == "correct"
        for cell in by_source.values():
            cell["precision"] = ratio(cell["correct"], cell["predicted"])
        wrong = [p for p in preds if p["outcome"] not in ("correct", "ignored")]
        missed = [m for row in rows for m in row["lists"][list_name]["missed"]]
        summary["lists"][list_name] = {
            "outcomes": outcomes,
            "precision": ratio(outcomes.get("correct", 0), judged),
            "recall": ratio(found, truths),
            "truths": truths,
            "by_source": dict(sorted(by_source.items())),
            "wrong_by_label": counted(f"{p['class']} <- {p.get('label')}" for p in wrong),
            "confusion": counted(
                f"{p['truth_class']} -> {p['class']}"
                for p in wrong
                if p["outcome"] in ("wrong_class", "wrong_group")
            ),
            "missed_why": counted(f"{m['class']}: {m.get('why')}" for m in missed),
            "per_class": {
                c: {
                    **cell,
                    "precision": ratio(cell["correct"], cell["predicted"]),
                    "recall": ratio(cell["correct"], cell["truths"]),
                }
                for c, cell in sorted(per_class.items())
            },
        }
    summary["scene"] = value_table([e for row in rows for e in row["scene"]])
    summary["attributes"] = value_table([e for row in rows for e in row["attributes"]])
    summary["caption_false"] = sum(len(row["caption_false"]) for row in rows)
    times = [row["total_ms"] for row in rows if row.get("total_ms")]
    summary["mean_total_s"] = round(sum(times) / len(times) / 1000, 1) if times else None
    return summary


# --- drafting -----------------------------------------------------------------------
def draft(result, name, file):
    """An unreviewed key entry from a v4 run: its confirmed and uncertain answers.

    Every value is the model's claim; a person fixes boxes, classes and attributes,
    deletes and adds entries, then sets "reviewed": true. Unknown values are left out,
    for the person to fill or leave unscored.
    """
    entry = {
        "file": file,
        "reviewed": False,
        "scene": {
            f: v
            for f, v in (result.get("scene") or {}).items()
            if f in SCENE_FIELDS and answered(v)
        },
        "caption_false_vi": [],
        "draft_from": name,
    }
    prefix = {"objects": "g", "text_regions": "t", "traces": "s"}
    for list_name in LISTS:
        items = []
        for index, obj in enumerate(result.get(list_name, []), start=1):
            attributes = {
                k: v for k, v in (obj.get("attributes") or {}).items() if k in VALUES or k in NESTED
            }
            attributes = {
                k: ({kk: vv for kk, vv in v.items() if answered(vv)} if isinstance(v, dict) else v)
                for k, v in attributes.items()
                if (isinstance(v, dict) and any(answered(x) for x in v.values())) or answered(v)
            }
            item = {
                "id": f"{prefix[list_name]}{index}",
                "class": obj["class"],
                "bbox": [round(v) for v in obj["bbox"]],
                "from": f"{obj['id']} {obj['status']}",
            }
            if list_name == "text_regions":
                legibility = attributes.pop("legibility", None)
                if answered(legibility):
                    item["legibility"] = legibility
                attributes = {}
            if attributes:
                item["attributes"] = attributes
            items.append(item)
        entry[list_name] = items
    return entry
