"""Work that used to be repeated on every image is now done once."""

import hashlib
import json
import uuid
from types import SimpleNamespace

import pytest
from PIL import Image
from tests_support import EchoDetector, person_backend

from app.storage import read


def run(image, root, backend, **kwargs):
    from app.pipeline import run_image

    output = root / str(uuid.uuid4())
    run_image(
        image,
        root,
        output,
        detector_factory=EchoDetector,
        caption_loader=lambda _: backend,
        **kwargs,
    )
    return output


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "source.png"
    Image.new("RGB", (96, 64), "white").save(path)
    return path


def test_normalized_png_is_written_without_reencoding(image, tmp_path):
    output = run(image, tmp_path, person_backend())
    meta = read(output / "response.json")["result"]["image"]
    digest = hashlib.sha256((output / "normalized.png").read_bytes()).hexdigest()
    assert digest == meta["normalized_sha256"]


def test_dino_files_are_hashed_once_when_caller_already_verified(tmp_path):
    pytest.importorskip("torch")
    from app.grounding import MODEL_ID, MODEL_REVISION
    from app.grounding_backend import CHECKPOINT_FILES, RECEIPT, GroundingBackend

    for name in CHECKPOINT_FILES:
        (tmp_path / name).write_text("x")
    receipt = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "sha256": {name: "0" * 64 for name in CHECKPOINT_FILES},
    }
    (tmp_path / RECEIPT).write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="Checksum"):
        GroundingBackend(SimpleNamespace(model_path=tmp_path, device="cpu")).load()
    verified = SimpleNamespace(model_path=tmp_path, device="cpu", checksums_verified=True)
    with pytest.raises(Exception) as error:
        GroundingBackend(verified).load()  # gets past hashing, fails loading dummy files
    assert "Checksum" not in str(error.value)
