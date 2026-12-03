"""Score caption results on hand-checked field photos (P0 of research-output-quality.md).

COCO has no Vietnamese descriptions, no person attributes and none of our six groups,
so the field photos get their own answer key. One JSON file:

{
  "version": 1,
  "images": {
    "busstop-2": {
      "file": "busstop-2.jpg",
      "reviewed": true,
      "objects": [
        {"id": "g1", "label": "person", "bbox": [x1, y1, x2, y2],
         "attributes_vi": [["nâu"], ["hoodie", "áo có mũ"]],
         "contradicts_vi": ["xanh đậm"]},
        {"id": "g9", "label": "person", "bbox": [...], "crowd": true}
      ],
      "relations": [{"subject": "g1", "predicate_vi": ["cầm"], "object": "g4"}],
      "also_present": ["bench"],
      "caption_false_vi": ["vali"]
    }
  }
}

- bbox: pixels of the EXIF-oriented image, the frame of the pipeline's bbox_2d.
- label: a catalog label (app/grounding_catalog.py); its group is the category.
- crowd: a box over people or things too small to tell apart; predictions on it are
  neither right nor wrong and it is not counted for recall.
- attributes_vi: what a correct description must say, one list of alternatives per
  attribute; contradicts_vi: phrases that would be false for this object.
- also_present: things visible but not boxed (catalog labels or Vietnamese names such
  as "ghế băng"), so the caption may mention them.
- caption_false_vi: phrases a caption of this image must not contain.

The matcher is deliberately simple (IoU, keyword checks); it counts, a person still
reads the overlays for anything it flags.
"""

import re

from app.grounding_catalog import LABEL_GROUP
from app.naming import READ_TEXT, VERB_LIKE, head, resolve, terms
from app.vision_results import canonical, concept, iou

ACCEPTED = ("confirmed", "corrected")


class AnswerKeyError(ValueError):
    pass


def check_key(key):
    """Raise AnswerKeyError on labels outside the catalog, bad boxes or dangling IDs."""
    for name, image in key["images"].items():
        ids = set()
        for obj in image.get("objects", []):
            label = canonical(obj["label"])
            if label not in LABEL_GROUP:
                raise AnswerKeyError(f"{name}/{obj['id']}: {obj['label']!r} is not a catalog label")
            x1, y1, x2, y2 = obj["bbox"]
            if not (x2 > x1 and y2 > y1):
                raise AnswerKeyError(f"{name}/{obj['id']}: empty bbox {obj['bbox']}")
            if obj["id"] in ids:
                raise AnswerKeyError(f"{name}/{obj['id']}: repeated ID")
            ids.add(obj["id"])
        for rel in image.get("relations", []):
            if rel["subject"] not in ids or rel["object"] not in ids:
                raise AnswerKeyError(f"{name}: relation {rel} names an unknown ID")
    return key


def predicted(result):
    """(accepted, uncertain, candidates) from a result in the new or the old layout."""
    objects = list(result.get("objects", []))
    candidates = list(result.get("candidates", []))
    if "candidates" not in result:  # before P0 everything sat in objects
        candidates = [o for o in objects if o.get("status") not in (*ACCEPTED, "uncertain")]
        objects = [o for o in objects if o.get("status") in (*ACCEPTED, "uncertain")]
    accepted = [o for o in objects if o.get("status") in ACCEPTED]
    uncertain = [o for o in objects if o.get("status") == "uncertain"]
    return accepted, uncertain, candidates


def final_label(obj):
    return canonical(obj.get("verified_label") or obj["label"])


def category_of(label):
    return LABEL_GROUP.get(canonical(label)) or LABEL_GROUP.get(concept(label))


def match(preds, truths, threshold):
    """Greedy by score: each prediction gets its outcome and the answer-key ID it hit.

    correct     IoU >= threshold with an unmatched truth of the same concept family
                (app.grounding_catalog.CONCEPT_FAMILIES, so skirt hits pants; the
                row's exact_label says whether the label itself was right)
    duplicate   same, but every such truth is already matched
    wrong_label IoU >= threshold only with truths of another family
    ignored     overlaps a crowd box
    spurious    overlaps nothing in the key
    """
    order = sorted(range(len(preds)), key=lambda i: -(preds[i].get("score") or 0))
    taken, outcomes = set(), [None] * len(preds)
    for i in order:
        pred = preds[i]
        family = concept(final_label(pred))
        scored = [
            (iou(pred["bbox_2d"], t["bbox"]), t)
            for t in truths
            if iou(pred["bbox_2d"], t["bbox"]) >= threshold
        ]
        scored.sort(key=lambda pair: -pair[0])
        same = [t for _, t in scored if not t.get("crowd") and concept(t["label"]) == family]
        free = [t for t in same if t["id"] not in taken]
        if free:
            taken.add(free[0]["id"])
            outcomes[i] = {"outcome": "correct", "truth": free[0]["id"]}
        elif same:
            outcomes[i] = {"outcome": "duplicate", "truth": same[0]["id"]}
        elif any(t.get("crowd") for _, t in scored):
            outcomes[i] = {"outcome": "ignored", "truth": None}
        elif scored:
            truth = next(t for _, t in scored if not t.get("crowd"))
            outcomes[i] = {"outcome": "wrong_label", "truth": truth["id"]}
        else:
            outcomes[i] = {"outcome": "spurious", "truth": None}
    return outcomes


def has(text, phrase):
    return re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", text.lower()) is not None


def describe_check(pred, truth):
    """Head noun, required attributes and contradictions of one description."""
    text = pred.get("description_vi") or ""
    kind, value = head(text)
    if kind == "label":
        matches = concept(value) == concept(truth["label"])
    else:  # a thing outside the groups ("thùng rác") is a mismatch; no known noun is unknown
        matches = False if kind == "outside" else None
    row = {
        "head": value,
        "head_matches": matches,
        "attributes": [
            any(has(text, alt) for alt in group) for group in truth.get("attributes_vi", [])
        ],
        "contradictions": [p for p in truth.get("contradicts_vi", []) if has(text, p)],
    }
    return row


def read_text(texts):
    """Quoted strings and all-caps words: text the model read off the photo."""
    found = []
    for text in texts:
        for m in READ_TEXT.finditer(text or ""):
            found.append(m.group(1) or m.group(0))
    return found


def caption_check(caption, image):
    """Catalog things the caption names that the key does not have.

    Labels are compared exactly, not by dedup family: a caption saying "vali" for a
    backpack is wrong although both are bags. Words that are mostly verbs ("kéo" is
    pull as well as scissors) are skipped.
    """
    present = {canonical(t["label"]) for t in image.get("objects", [])}
    for item in image.get("also_present", []):
        kind, value = (
            ("label", canonical(item)) if canonical(item) in LABEL_GROUP else resolve(item)
        )
        if kind == "label":
            present.add(value)
    mentioned, unsupported = [], []
    for phrase, kind, value in terms(caption):
        if kind != "label" or phrase in VERB_LIKE:
            continue
        mentioned.append(value)
        if value not in present:
            unsupported.append(value)
    return {
        "mentioned": mentioned,
        "unsupported": unsupported,
        "false_phrases": [p for p in image.get("caption_false_vi", []) if has(caption or "", p)],
        "read_text": read_text([caption]),
    }


def relation_check(relations, outcomes, preds, image):
    """Predicted relations against the key, through the object matches."""
    to_truth = {
        p["id"]: o["truth"]
        for p, o in zip(preds, outcomes, strict=True)
        if o["outcome"] == "correct"
    }
    truths = image.get("relations", [])
    hit, rows = set(), []
    for rel in relations:
        subject, obj = to_truth.get(rel["subject_id"]), to_truth.get(rel["object_id"])
        found = None
        for index, truth in enumerate(truths):
            if (
                truth["subject"] == subject
                and truth["object"] == obj
                and any(has(rel.get("predicate_vi", ""), p) for p in truth["predicate_vi"])
            ):
                found = index
                break
        if found is not None:
            hit.add(found)
        rows.append({**rel, "correct": found is not None})
    return {"predicted": rows, "truths": len(truths), "found": len(hit)}


def score_image(result, image, threshold=0.5):
    accepted, uncertain, candidates = predicted(result)
    truths = image.get("objects", [])
    outcomes = match(accepted, truths, threshold)
    by_truth = {t["id"]: t for t in truths}
    objects = []
    for pred, outcome in zip(accepted, outcomes, strict=True):
        row = {
            "id": pred["id"],
            "label": final_label(pred),
            "category": category_of(final_label(pred)),
            "status": pred["status"],
            "name_vi": pred.get("name_vi"),
            **outcome,
        }
        truth = by_truth.get(outcome["truth"])
        if truth is not None:
            row["truth_label"] = canonical(truth["label"])
            # Matching uses dedup families (skirt ~ pants); naming quality needs the label.
            row["exact_label"] = row["label"] == row["truth_label"]
            row["right_group"] = row["category"] == category_of(truth["label"])
            row["description"] = describe_check(pred, truth)
        objects.append(row)
    found = {o["truth"] for o in objects if o["outcome"] == "correct"}
    countable = [t for t in truths if not t.get("crowd")]
    missed = [t for t in countable if t["id"] not in found]
    # Where the missed ones went: unchecked detections that would have hit them.
    elsewhere = match(uncertain + candidates, missed, threshold) if missed else []
    reached = {}
    for pred, outcome in zip(uncertain + candidates, elsewhere, strict=True):
        if outcome["outcome"] == "correct":
            reached[outcome["truth"]] = pred.get("status")
    return {
        "objects": objects,
        "uncertain": len(uncertain),
        "missed": [
            {
                "id": t["id"],
                "label": canonical(t["label"]),
                "category": category_of(t["label"]),
                "box_reached_as": reached.get(t["id"]),
            }
            for t in missed
        ],
        "truths": len(countable),
        "truth_people": sum(1 for t in countable if concept(t["label"]) == "person"),
        "relations": relation_check(result.get("relations", []), outcomes, accepted, image),
        "caption": caption_check(result.get("caption"), image),
        "read_text_in_descriptions": read_text(o.get("description_vi") for o in accepted),
    }


def ratio(a, b):
    return round(a / b, 3) if b else None


def summarize(rows):
    """Totals over scored images: precision per group, recall, descriptions, relations."""
    objects = [o for r in rows for o in r["objects"]]
    counts = {}
    for o in objects:
        counts[o["outcome"]] = counts.get(o["outcome"], 0) + 1
    judged = [o for o in objects if o["outcome"] != "ignored"]
    groups = {}
    for o in judged:
        cell = groups.setdefault(o["category"], {"accepted": 0, "correct": 0})
        cell["accepted"] += 1
        cell["correct"] += o["outcome"] == "correct"
    for cell in groups.values():
        cell["precision"] = ratio(cell["correct"], cell["accepted"])
    truths = sum(r["truths"] for r in rows)
    people = sum(r["truth_people"] for r in rows)
    found_people = sum(
        1 for o in objects if o["outcome"] == "correct" and o.get("truth_label") == "person"
    )
    described = [o["description"] for o in objects if "description" in o]
    heads = [d["head_matches"] for d in described if d["head_matches"] is not None]
    attributes = [a for d in described for a in d["attributes"]]
    relations = [rel for r in rows for rel in r["relations"]["predicted"]]
    return {
        "images": len(rows),
        "accepted": len(judged),
        "outcomes": counts,
        "precision": ratio(counts.get("correct", 0), len(judged)),
        "precision_exact_label": ratio(
            sum(1 for o in judged if o["outcome"] == "correct" and o["exact_label"]), len(judged)
        ),
        "precision_by_group": groups,
        "recall": ratio(counts.get("correct", 0), truths),
        "recall_people": ratio(found_people, people),
        "missed_by_stage": _missed_by_stage(rows),
        "description_head_mismatch": ratio(heads.count(False), len(heads)),
        "attribute_hits": ratio(sum(attributes), len(attributes)),
        "contradictions": sum(len(d["contradictions"]) for d in described),
        "relations_predicted": len(relations),
        "relation_precision": ratio(sum(r["correct"] for r in relations), len(relations)),
        "relation_recall": ratio(
            sum(r["relations"]["found"] for r in rows), sum(r["relations"]["truths"] for r in rows)
        ),
        "caption_unsupported": sum(len(r["caption"]["unsupported"]) for r in rows),
        "caption_false_phrases": sum(len(r["caption"]["false_phrases"]) for r in rows),
        "read_text": sum(
            len(r["caption"]["read_text"]) + len(r["read_text_in_descriptions"]) for r in rows
        ),
    }


def _missed_by_stage(rows):
    stages = {}
    for row in rows:
        for miss in row["missed"]:
            stage = miss["box_reached_as"] or "no_box"
            stages[stage] = stages.get(stage, 0) + 1
    return stages


def draft(result, name, file):
    """An answer key entry to start from: the run's accepted objects, all unreviewed.

    Every box and label in it is the model's claim; a person fixes, deletes and adds
    objects, then sets "reviewed": true. Scoring refuses unreviewed images.
    """
    accepted, uncertain, _ = predicted(result)
    objects = []
    for index, obj in enumerate(accepted + uncertain, start=1):
        objects.append(
            {
                "id": f"g{index}",
                "label": final_label(obj),
                "bbox": [round(v) for v in obj["bbox_2d"]],
                "from": f"{obj['id']} {obj['status']}",
                "description_vi": obj.get("description_vi"),
                "attributes_vi": [],
            }
        )
    return {
        "file": file,
        "reviewed": False,
        "objects": objects,
        "relations": [],
        "also_present": [],
        "caption_false_vi": [],
        "draft_from": name,
    }
