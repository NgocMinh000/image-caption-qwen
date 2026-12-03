"""P0: accepted objects apart from unchecked detections, and the field answer key."""

import pytest

from app import results
from app.naming import head
from evaluation import field


def det(identifier, label, category, box, status, score=0.5, **extra):
    return {
        "id": identifier,
        "label": label,
        "category": category,
        "bbox_2d": box,
        "score": score,
        "status": status,
        **extra,
    }


# --- result layout --------------------------------------------------------------
def test_split_keeps_only_checked_objects_and_lists_accepted_ids_per_group():
    merged = [
        det("a", "person", "person", [0, 0, 10, 10], "confirmed"),
        det(
            "b", "stun gun", "tool_or_weapon_like", [0, 0, 5, 5], "corrected", verified_label="hoe"
        ),
        det("c", "necklace", "personal_asset", [1, 1, 2, 2], "uncertain"),
        det("d", "baseball bat", "tool_or_weapon_like", [0, 0, 5, 5], "rejected"),
        det("e", "person", "person", [0, 0, 10, 10], "duplicate", duplicate_of="a"),
        det(
            "f",
            "chisel",
            "tool_or_weapon_like",
            [3, 3, 4, 4],
            "not_captioned",
            not_captioned={"reason": "region_limit"},
        ),
        det("g", "bicycle bicycle", "vehicle", [0, 0, 9, 9], "confirmed"),
    ]
    objects, candidates, groups = results.split(merged)
    assert [o["id"] for o in objects] == ["a", "b", "c", "g"]
    assert [o["accepted"] for o in objects] == [True, True, False, True]
    assert [o["id"] for o in candidates] == ["d", "e", "f"]
    assert all("category" not in o for o in candidates)
    assert candidates[2]["detector_category"] == "tool_or_weapon_like"
    assert groups["tool_or_weapon_like"] == ["b"]  # the chisel never reaches a group
    assert groups["person"] == ["a"] and groups["vehicle"] == ["g"]
    assert groups["personal_asset"] == []  # uncertain is not a result
    assert set(groups) == set(results.GROUPS) and len(groups) == 6
    assert objects[3]["label"] == "bicycle" and objects[3]["detector_phrase"] == "bicycle bicycle"
    assert merged[6]["label"] == "bicycle bicycle"  # input untouched


def test_all_objects_restores_every_box_with_its_detector_group():
    objects, candidates, groups = results.split(
        [
            det("a", "person", "person", [0, 0, 1, 1], "confirmed"),
            det("b", "crowbar", "tool_or_weapon_like", [0, 0, 1, 1], "not_captioned"),
        ]
    )
    every = results.all_objects({"objects": objects, "candidates": candidates})
    assert [(o["id"], o["category"]) for o in every] == [
        ("a", "person"),
        ("b", "tool_or_weapon_like"),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Túi xách màu nâu, đang được người phụ nữ cầm.", ("label", "handbag")),
        ("Một em gái mặc áo trắng, đang viết bài.", ("label", "person")),
        ("Thùng rác màu xanh trên vỉa hè.", ("outside", "thùng rác")),
        ("Màu xanh dương nhạt, có quai đeo và khoá kéo bạc.", (None, None)),
    ],
)
def test_head_reads_the_subject_of_a_description(text, expected):
    assert head(text) == expected


# --- answer key -----------------------------------------------------------------
KEY_IMAGE = {
    "file": "x.jpg",
    "reviewed": True,
    "objects": [
        {
            "id": "g1",
            "label": "person",
            "bbox": [0, 0, 100, 200],
            "attributes_vi": [["nâu"], ["hoodie", "áo có mũ"]],
            "contradicts_vi": ["xanh đậm"],
        },
        {"id": "g2", "label": "pants", "bbox": [200, 200, 260, 260]},
        {"id": "g3", "label": "backpack", "bbox": [20, 40, 80, 120]},
        {"id": "g4", "label": "person", "bbox": [500, 0, 520, 30], "crowd": True},
        {"id": "g5", "label": "car", "bbox": [700, 100, 900, 200]},
    ],
    "relations": [{"subject": "g1", "predicate_vi": ["đeo"], "object": "g3"}],
    "also_present": ["ghế băng"],
    "caption_false_vi": ["vali"],
}


def result_for_key():
    accepted = [
        det(
            "p1",
            "person",
            "person",
            [0, 0, 100, 200],
            "confirmed",
            0.9,
            description_vi="Người đàn ông mặc áo có mũ màu nâu, áo khoác xanh đậm.",
        ),
        det(
            "p2",
            "person",
            "person",
            [2, 0, 100, 198],
            "confirmed",
            0.6,
            description_vi="Người đàn ông.",
        ),
        det(
            "p3",
            "skirt",
            "personal_asset",
            [200, 200, 260, 260],
            "confirmed",
            0.8,
            name_vi="chân váy",
            description_vi="Quần short màu kem.",
        ),
        det(
            "p4",
            "backpack",
            "personal_asset",
            [20, 40, 80, 120],
            "confirmed",
            0.7,
            description_vi="Ba lô đen có logo 'VANS'.",
        ),
        det("p5", "person", "person", [501, 0, 520, 30], "confirmed", 0.5),
        det(
            "p6",
            "shopping bag",
            "personal_asset",
            [1000, 0, 1050, 50],
            "confirmed",
            0.4,
            description_vi="Thùng rác xanh.",
        ),
    ]
    candidates = [
        det("c1", "car", "vehicle", [700, 100, 900, 200], "not_captioned"),
    ]
    for c in candidates:
        c["detector_category"] = c.pop("category")
    return {
        "caption": "Một người đeo ba lô đứng cạnh ghế băng, tay kéo vali và cầm điện thoại.",
        "objects": accepted,
        "candidates": candidates,
        "relations": [
            {"subject_id": "p1", "predicate_vi": "đeo", "object_id": "p4", "status": "confirmed"},
            {"subject_id": "p1", "predicate_vi": "cầm", "object_id": "p3", "status": "uncertain"},
        ],
    }


def test_score_image_separates_right_wrong_duplicate_and_spurious_objects():
    key = field.check_key({"version": 1, "images": {"x": KEY_IMAGE}})
    row = field.score_image(result_for_key(), key["images"]["x"])
    outcomes = {o["id"]: o["outcome"] for o in row["objects"]}
    assert outcomes == {
        "p1": "correct",
        "p2": "duplicate",
        "p3": "correct",  # shorts (pants) named skirt: same family, wrong label
        "p4": "correct",
        "p5": "ignored",  # a crowd box
        "p6": "spurious",
    }
    p1 = next(o for o in row["objects"] if o["id"] == "p1")
    assert p1["description"]["attributes"] == [True, True]
    assert p1["description"]["contradictions"] == ["xanh đậm"]
    p3 = next(o for o in row["objects"] if o["id"] == "p3")
    assert p3["right_group"] is True and p3["truth_label"] == "pants"
    assert p3["exact_label"] is False
    assert row["missed"] == [
        {"id": "g5", "label": "car", "category": "vehicle", "box_reached_as": "not_captioned"},
    ]
    assert row["relations"]["found"] == 1 and row["relations"]["truths"] == 1
    assert [r["correct"] for r in row["relations"]["predicted"]] == [True, False]
    caption = row["caption"]
    assert caption["false_phrases"] == ["vali"]
    # "kéo" (pull) is no scissors; a suitcase is no backpack; the bench is in also_present
    assert caption["unsupported"] == ["suitcase", "phone"]
    assert row["read_text_in_descriptions"] == ["VANS"]

    summary = field.summarize([row])
    assert summary["accepted"] == 5  # the crowd hit is not judged
    assert summary["precision"] == 0.6
    assert summary["precision_exact_label"] == 0.4
    assert summary["recall"] == 0.75  # 3 of 4 countable truths
    assert summary["recall_people"] == 1.0
    assert summary["missed_by_stage"] == {"not_captioned": 1}
    assert summary["relation_precision"] == 0.5


def test_old_layout_results_are_scored_the_same_way():
    new = result_for_key()
    old = {
        **new,
        "objects": new["objects"]
        + [{**c, "category": c["detector_category"]} for c in new["candidates"]],
    }
    del old["candidates"]
    image = field.check_key({"version": 1, "images": {"x": KEY_IMAGE}})["images"]["x"]
    assert field.score_image(old, image)["missed"] == field.score_image(new, image)["missed"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"label": "spaceship"}, "not a catalog label"),
        ({"bbox": [10, 10, 5, 20]}, "empty bbox"),
    ],
)
def test_answer_key_rejects_unknown_labels_and_bad_boxes(change, message):
    broken = {**KEY_IMAGE, "objects": [{**KEY_IMAGE["objects"][0], **change}]}
    broken["relations"] = []
    with pytest.raises(field.AnswerKeyError, match=message):
        field.check_key({"version": 1, "images": {"x": broken}})


def test_draft_entry_is_unreviewed_and_built_from_kept_objects_only():
    entry = field.draft(result_for_key(), "run.json", "x.jpg")
    assert entry["reviewed"] is False
    assert len(entry["objects"]) == 6  # accepted ones; the unchecked car is left out
    assert entry["objects"][2]["label"] == "skirt"  # the model's claim, to be fixed by hand


def test_score_field_cli_drafts_refuses_unreviewed_and_scores_reviewed(
    tmp_path, capsys, monkeypatch
):
    import json

    from scripts import score_field

    runs = tmp_path / "runs"
    runs.mkdir()
    (runs / "x.json").write_text(
        json.dumps({"status": "ok", "result": result_for_key()}), encoding="utf-8"
    )
    key = tmp_path / "key.json"
    report_path = tmp_path / "score.json"

    def cli(*argv):
        monkeypatch.setattr("sys.argv", ["score_field.py", *argv])
        score_field.main()

    def score():
        cli("score", "--key", str(key), "--results", str(runs), "--out", str(report_path))
        return json.loads(report_path.read_text(encoding="utf-8"))

    cli("draft", "--results", str(runs), "--key", str(key))
    drafted = json.loads(key.read_text(encoding="utf-8"))
    assert drafted["images"]["x"]["reviewed"] is False
    report = score()
    assert report["skipped"] == {"x": "not reviewed"} and report["images"] == []

    drafted["images"]["x"] = KEY_IMAGE
    key.write_text(json.dumps(drafted, ensure_ascii=False), encoding="utf-8")
    cli("draft", "--results", str(runs), "--key", str(key))  # keeps the reviewed entry
    assert json.loads(key.read_text(encoding="utf-8"))["images"]["x"]["reviewed"] is True
    assert score()["summary"]["precision"] == 0.6
    assert "accepted  6" in capsys.readouterr().out
