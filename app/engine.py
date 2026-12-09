"""Keep detectors and Qwen loaded across images (web server, evaluation runs).

run_image loads detectors, runs them and closes them before Qwen, which suits one
image from the command line. Serving many images that way reloads ~6 GB per image.
The engine hands run_image a detector whose load/close are no-ops after the first
load and a caption loader that returns the same backend, so the same pipeline code
runs either way. It needs VRAM for DINO, OWLv2 and Qwen at once.
"""

import threading
from pathlib import Path

from app.checkpoint import QWEN_DIRECTORY
from app.profiles import DEFAULT_PROFILE


class Persistent:
    """A detector run_image may load and close per image; it loads once in fact.

    A run asking for another grounding checkpoint replaces the loaded detectors.
    """

    def __init__(self, factory):
        self.factory, self.inner, self.key = factory, None, None

    def __call__(self, models_root, grounding="dino"):
        key = (str(models_root), grounding)
        if self.inner is not None and self.key != key:
            self.shutdown()
        if self.inner is None:
            inner = self.factory(models_root, grounding=grounding)
            inner.load()
            self.inner, self.key = inner, key
        return self

    def load(self):
        pass

    def close(self):
        pass

    def detect(self, *args, **kwargs):
        return self.inner.detect(*args, **kwargs)

    def shutdown(self):
        if self.inner is not None:
            self.inner.close()
            self.inner = self.key = None


class Engine:
    def __init__(self, models_root, detector_factory=None, caption_loader=None):
        from app.detection import DetectionBackend
        from app.qwen_backend import load_runtime

        self.models_root = Path(models_root)
        self.detectors = Persistent(detector_factory or DetectionBackend)
        self.loader, self.backend = caption_loader or load_runtime, None
        self.lock = threading.Lock()  # one GPU job at a time

    def caption_backend(self, path=None):
        if self.backend is None:
            self.backend = self.loader(path or self.models_root / QWEN_DIRECTORY)
        return self.backend

    def status(self):
        return {
            "detectors_loaded": self.detectors.inner is not None,
            "caption_loaded": self.backend is not None,
            "busy": self.lock.locked(),
        }

    def run(self, image_path, output, profile=DEFAULT_PROFILE, overrides=None, **kwargs):
        from app.pipeline import run_image

        with self.lock:
            return run_image(
                image_path,
                self.models_root,
                output,
                detector_factory=self.detectors,
                caption_loader=self.caption_backend,
                profile=profile,
                overrides=overrides,
                **kwargs,
            )

    def close(self):
        self.detectors.shutdown()
        self.backend = None

    def release(self):
        """Close the models and hand their GPU memory back (after an out-of-memory
        error, or when the server has been idle and the GPU is shared)."""
        import gc

        with self.lock:
            self.close()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
