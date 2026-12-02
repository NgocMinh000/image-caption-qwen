"""Work that used to be repeated on every image is now done once."""

import hashlib
import json
import uuid
from types import SimpleNamespace

import pytest
from PIL import Image
from tests_support import EchoDetector, ParityCaption

from app.region_token_backend import parity_key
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
        profile="v1",
        **kwargs,
    )
    return output


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "source.png"
    Image.new("RGB", (96, 64), "white").save(path)
    return path


def test_parity_runs_once_per_runtime_and_can_be_forced(image, tmp_path):
    backend = ParityCaption()
    first = run(image, tmp_path, backend)
    assert backend.parity_calls == 1 and not read(first / "native-parity.json")["cached"]
    fresh = ParityCaption()  # a new process loading the same runtime
    second = run(image, tmp_path, fresh)
    assert fresh.parity_calls == 0 and fresh.parity_verified
    assert read(second / "native-parity.json")["cached"]
    run(image, tmp_path, fresh, recheck_parity=True)
    assert fresh.parity_calls == 1
    changed = ParityCaption(manifest={"checkpoint": {"repo_id": "other"}})
    run(image, tmp_path, changed)
    assert changed.parity_calls == 1


def test_failed_parity_is_not_cached(image, tmp_path):
    with pytest.raises(ValueError, match="parity failed"):
        run(image, tmp_path, ParityCaption(fail=True))
    assert not list((tmp_path / ".parity-cache").glob("*.json"))
    backend = ParityCaption()
    run(image, tmp_path, backend)
    assert backend.parity_calls == 1


def test_parity_key_tracks_runtime_manifest():
    assert parity_key({"device": "a"}) == parity_key({"device": "a"})
    assert parity_key({"device": "a"}) != parity_key({"device": "b"})


def test_normalized_png_is_written_without_reencoding(image, tmp_path):
    output = run(image, tmp_path, ParityCaption())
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
