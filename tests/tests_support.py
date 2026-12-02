"""Model substitutes shared by pipeline tests."""


class EchoDetector:
    def __init__(self, root):
        pass

    def load(self):
        pass

    def close(self):
        pass

    def detect(self, source, image, group, thresholds, on_forward, labels=None):
        on_forward("started")
        on_forward("completed")
        if group != "person" or source != "dino":
            return {"boxes": [], "scores": [], "text_labels": []}
        return {"boxes": [[0, 0, 32, 32]], "scores": [0.9], "text_labels": ["person"]}


class ParityCaption:
    def __init__(self, manifest=None, fail=False):
        self.manifest = manifest or {"checkpoint": {"repo_id": "fixture"}}
        self.fail = fail
        self.parity_calls = 0
        self.parity_verified = False

    def verify_native_parity(self, image):
        self.parity_calls += 1
        if self.fail:
            raise ValueError("Native processor assembly parity failed: input_ids")
        self.parity_verified = True
        return {"native_inputs_equal": True, "argmax_equal": True}

    def caption_crops(self, image, rows, attempt, config, on_event=None):
        self.crop_calls = getattr(self, "crop_calls", 0) + 1
        return self.answer(rows)

    def caption(self, image, rows, attempt):
        assert self.parity_verified
        return self.answer(rows)

    def answer(self, rows):
        return {
            "caption": "Người.",
            "relations": [],
            "objects": [
                {
                    "id": r["id"],
                    "name_vi": "Người",
                    "description_vi": "Người.",
                    "status": "confirmed",
                    "duplicate_of": None,
                }
                for r in rows
            ],
        }
