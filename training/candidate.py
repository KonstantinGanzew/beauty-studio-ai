"""Load only the declared, checksum-verified research ONNX contract. No PyTorch required."""
import json

import numpy as np
import onnxruntime as ort

from beautystudio.model_store import digest

from .data import local_path, validate_manifest


class Candidate:
    def __init__(self, directory):
        self.card = json.loads((directory / "model-card.json").read_text(encoding="utf-8"))
        card = self.card
        if card.get("format_version") != 1 or card.get("architecture") != "defect-unet-v1":
            raise ValueError("Unsupported model card.")
        if card.get("production_enabled") is not False:
            raise ValueError("This tool expects a research candidate, not a production model card.")
        self.path = local_path(directory, card["filename"])
        if digest(self.path) != card["sha256"]:
            raise ValueError("Model checksum mismatch.")
        shape = card["input"]["shape"]
        if (len(shape) != 4 or shape[:2] != [1, 3] or type(shape[2]) is not int
                or shape[2] != shape[3] or not 32 <= shape[2] <= 512 or shape[2] % 8):
            raise ValueError("Invalid fixed-tile model contract.")
        self.tile = shape[2]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(self.path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "image" or inputs[0].shape != shape
                or inputs[0].type != "tensor(float)" or len(outputs) != 1
                or outputs[0].name != "logits" or outputs[0].shape != [1, 1, self.tile, self.tile]
                or outputs[0].type != "tensor(float)"):
            raise ValueError("ONNX graph does not match the model card contract.")

    def predict(self, image):
        logits = self.session.run(["logits"], {"image": image})[0]
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite model logits.")
        return 1 / (1 + np.exp(-np.clip(logits, -80, 80)))

    def dataset(self, manifest):
        data, audit = validate_manifest(manifest)
        if audit["fingerprint"] != self.card["data_audit"]["fingerprint"]:
            raise ValueError("Evaluation must use the held-out split in the original dataset manifest.")
        return data, audit
