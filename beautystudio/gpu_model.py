"""Verified, locally derived DirectML graph; original model stays intact."""
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .model_store import digest

# Produced with ONNX 1.18.0 from the pinned LaMa export. Change the recipe/name
# and revalidate CPU/GPU equivalence whenever the transformation changes.
DERIVED_SHA256 = "59a5531f9e1066fd76e2adfd9fbb0f4d36ea1e84206bb4cef3f055505bc262f9"
_lock = Lock()


def directml_model(source: Path) -> Path:
    destination = source.parent / "derived" / "lama-dml-v1.onnx"
    with _lock:
        if destination.is_file() and digest(destination) == DERIVED_SHA256:
            return destination
        from .onnx_compat import prepare

        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, suffix=".onnx", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            count = prepare(source, temporary)
            if count != 144 or digest(temporary) != DERIVED_SHA256:
                raise ValueError("DirectML graph does not match the validated conversion recipe.")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination
