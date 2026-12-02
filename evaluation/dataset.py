"""Evaluation set format and the COCO val2017 importer.

An evaluation set is a directory with `dataset.json` and the images it names:

    {"name": ..., "source": ..., "categories": [...],
     "images": [{"id", "file", "width", "height",
                 "objects": [{"category", "bbox" (xyxy pixels), "area", "iscrowd"}],
                 "captions_en": [...], "captions_vi": [...]}]}

`categories` lists every category the annotations are exhaustive for: an object of
such a category that is absent from `objects` is absent from the image. Metrics rely
on this to call a mention or a detection wrong.
"""

import json
import random
import urllib.request
import zipfile
from pathlib import Path

from app.storage import read, save

COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{}"


def load(directory):
    directory = Path(directory)
    data = read(directory / "dataset.json")
    for image in data["images"]:
        image["path"] = directory / image["file"]
    return data


def coco_subset(instances, captions, count, seed):
    """Seeded uniform sample of val2017, with images that have no annotations kept.

    Uniform sampling keeps COCO's natural mix of animals, food and scenes, which the
    detector vocabulary does not cover; that gap is part of what is measured.
    """
    names = {c["id"]: c["name"] for c in instances["categories"]}
    images = sorted(instances["images"], key=lambda i: i["id"])
    chosen = random.Random(seed).sample(images, min(count, len(images)))
    by_image = {}
    for ann in instances["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    texts = {}
    for row in captions["annotations"]:
        texts.setdefault(row["image_id"], []).append(row["caption"].strip())
    rows = []
    for image in sorted(chosen, key=lambda i: i["id"]):
        objects = []
        for ann in sorted(by_image.get(image["id"], []), key=lambda a: a["id"]):
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            objects.append(
                {
                    "category": names[ann["category_id"]],
                    "bbox": [x, y, x + w, y + h],
                    "area": ann["area"],
                    "iscrowd": bool(ann["iscrowd"]),
                }
            )
        rows.append(
            {
                "id": str(image["id"]),
                "file": f"images/{image['file_name']}",
                "width": image["width"],
                "height": image["height"],
                "objects": objects,
                "captions_en": texts.get(image["id"], []),
                "captions_vi": [],
            }
        )
    return {
        "name": f"coco-val2017-{len(rows)}-seed{seed}",
        "source": "COCO val2017 (instances + captions); images under their Flickr licenses",
        "categories": [c["name"] for c in sorted(instances["categories"], key=lambda c: c["id"])],
        "images": rows,
    }


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    partial.replace(path)


def prepare_coco(output, count=200, seed=0, annotations=None, images=None, cache=None):
    """Write a COCO subset to `output`.

    annotations: directory holding instances_val2017.json and captions_val2017.json;
        downloaded into `cache` when omitted.
    images: local val2017 directory; missing files are downloaded one by one.
    """
    output = Path(output)
    if (output / "dataset.json").exists():
        raise FileExistsError(f"{output} already holds a dataset")
    if annotations is None:
        cache = Path(cache or output.parent / ".coco-cache")
        annotations = cache / "annotations"
        if not (annotations / "instances_val2017.json").exists():
            archive = cache / "annotations_trainval2017.zip"
            if not archive.exists():
                download(COCO_ANNOTATIONS_URL, archive)
            with zipfile.ZipFile(archive) as bundle:
                for name in ("instances_val2017.json", "captions_val2017.json"):
                    bundle.extract(f"annotations/{name}", cache)
    annotations = Path(annotations)
    instances = json.loads((annotations / "instances_val2017.json").read_text())
    captions = json.loads((annotations / "captions_val2017.json").read_text())
    data = coco_subset(instances, captions, count, seed)
    for row in data["images"]:
        target = output / row["file"]
        if target.exists():
            continue
        name = Path(row["file"]).name
        local = Path(images) / name if images else None
        if local and local.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(local.read_bytes())
        else:
            download(COCO_IMAGE_URL.format(name), target)
    save(output / "dataset.json", data)
    return data
