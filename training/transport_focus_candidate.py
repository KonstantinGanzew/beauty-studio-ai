"""The matched global/focused rankers share the same source-only ONNX input contract."""
import json
from pathlib import Path

from beautystudio.model_store import digest
from training.transport_candidate import TransportCandidate


class TransportFocusCandidate(TransportCandidate):
    def __init__(self, directory, device="cpu", profile_prefix=None):
        if device not in ("cpu", "dml"):
            raise ValueError("Select cpu or dml.")
        directory = Path(directory)
        self.card = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        self.path = directory / "model.onnx"
        architectures = {"native-skin-donor-ranker-48-v1", "native-skin-donor-ranker-focused-48-v1"}
        if self.card["architecture"] not in architectures or digest(self.path) != self.card["onnx_sha256"]:
            raise ValueError("Invalid matched donor-ranker export card.")
        self.session = None
        self.device, self.fallback = device, None
        self.profile_prefix, self.profile_paths = profile_prefix, []
        try:
            self._load(device)
        except Exception as error:
            if device == "cpu":
                raise
            self._cpu(error)
