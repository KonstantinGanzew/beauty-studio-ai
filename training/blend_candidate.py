"""Pinned learned blend-map candidate; not registered as a Photoshop model."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from beautystudio.model_store import ROOT, digest

from .blemish_candidate import MODEL_ID, REVISION, SOURCE_CARD, acquire

FILES = {
    "pytorch_model.pt": (53646276, "760d0c0b95c4e0a692165677fe2b82dbdf8fbbd4a3780ca966599c627b082993"),
    "README.md": (5017, "c48fae6c29d05c065867b830b7393d6e60a32fae875726b7e8d2c4e7258512b9"),
}
ARCHITECTURE = "modelscope-skin-blend-map-v1"


def load_generator(directory):
    import torch

    from .blend_network import BlendUNet

    for name, (size, checksum) in FILES.items():
        path = directory / name
        if path.stat().st_size != size or digest(path) != checksum:
            raise ValueError("Pinned blend-model artifact mismatch.")
    state = torch.load(directory / "pytorch_model.pt", map_location="cpu", weights_only=True)
    model = BlendUNet().eval()
    model.load_state_dict(state["generator"], strict=True)
    return model


def export_model(source, destination):
    import torch

    from .blend_network import BlendInput

    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Use a new or empty blend export directory.")
    torch.set_num_threads(4)
    model = BlendInput(load_generator(source)).eval()
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "skin-blend.onnx"
    example = torch.rand(1, 3, 512, 512) * 255
    torch.onnx.export(model, example, path, input_names=["image"], output_names=["blend"],
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    checks = []
    with torch.inference_mode():
        for seed in (14, 2026):
            image = np.random.default_rng(seed).uniform(0, 255, (1, 3, 512, 512)).astype(np.float32)
            expected = model(torch.from_numpy(image)).numpy()
            actual = session.run(None, {"image": image})[0]
            error = float(np.max(np.abs(actual - expected)))
            if error > 1e-4:
                raise ValueError(f"Blend export difference {error} exceeds 1e-4.")
            checks.append({"seed": seed, "maximum_absolute_difference": error})
    card = {"format_version": 1, "architecture": ARCHITECTURE, "model_id": MODEL_ID,
            "source": SOURCE_CARD, "source_revision": REVISION,
            "source_checkpoint_sha256": FILES["pytorch_model.pt"][1],
            "filename": path.name, "sha256": digest(path), "bytes": path.stat().st_size,
            "license": "Apache-2.0 (publisher model card)", "copyright": "Alibaba, Inc. and its affiliates",
            "production_enabled": False, "quality_status": "unvalidated-field-projection",
            "training_performed_by_this_project": False, "export_checks": checks,
            "input": "RGB float32 0..255, fixed 1x3x512x512",
            "output": "RGB blend map 0..1, fixed 1x3x512x512; neutral value 0.5",
            "limitations": ["Pretrained general skin blend map, not separately trained Skin Tone or Dodge & Burn.",
                            "Our photometric projections differ from the original application operator.",
                            "No professional Beauty quality or body-retouch validation."]}
    (destination / "model-card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    shutil.copyfile(source / "README.md", destination / "upstream-model-card.md")
    shutil.copyfile(ROOT / "licenses/Apache-2.0.txt", destination / "Apache-2.0.txt")
    return card


class BlendCandidate:
    def __init__(self, directory, device="auto"):
        self.card = json.loads((directory / "model-card.json").read_text(encoding="utf-8"))
        card = self.card
        if (card.get("format_version") != 1 or card.get("architecture") != ARCHITECTURE
                or card.get("production_enabled") is not False or card.get("filename") != "skin-blend.onnx"
                or card.get("source_checkpoint_sha256") != FILES["pytorch_model.pt"][1]
                or device not in ("auto", "cpu")):
            raise ValueError("Unsupported blend model card or device.")
        self.path = directory / card["filename"]
        if digest(self.path) != card.get("sha256") or self.path.stat().st_size != card.get("bytes"):
            raise ValueError("Blend model checksum mismatch.")
        self.fallback = None
        providers = ["CPUExecutionProvider"]
        if device == "auto" and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        try:
            self.session = self.create_session(providers)
        except Exception as error:
            if len(providers) == 1:
                raise
            self.fallback = "DirectML -> CPU: " + type(error).__name__
            self.session = self.create_session(["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "image" or inputs[0].type != "tensor(float)"
                or inputs[0].shape != [1, 3, 512, 512] or len(outputs) != 1 or outputs[0].name != "blend"
                or outputs[0].shape != [1, 3, 512, 512] or outputs[0].type != "tensor(float)"):
            raise ValueError("Unexpected blend ONNX graph contract.")

    def create_session(self, providers):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(str(self.path), sess_options=options, providers=providers)

    def predict(self, rgb):
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3
                or min(rgb.shape[:2]) < 1 or rgb.shape[0] * rgb.shape[1] > 60_000_000):
            raise ValueError("Expected nonempty RGB8 <=60 MP.")
        analysis = cv2.resize(rgb.astype(np.float32), (512, 512), interpolation=cv2.INTER_LINEAR)
        image = np.ascontiguousarray(analysis.transpose(2, 0, 1)[None])
        try:
            values = self.session.run(None, {"image": image})[0]
        except Exception as error:
            if "DmlExecutionProvider" not in self.session.get_providers():
                raise
            self.fallback = "DirectML -> CPU: " + type(error).__name__
            self.session = self.create_session(["CPUExecutionProvider"])
            values = self.session.run(None, {"image": image})[0]
        blend = values[0].transpose(1, 2, 0)
        if blend.shape != (512, 512, 3) or not np.isfinite(blend).all() or blend.min() < 0 or blend.max() > 1:
            raise ValueError("Invalid learned blend map.")
        return analysis / 255., blend


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/modelscope-blend/source"))
    parser.add_argument("--output", type=Path, default=Path("runs/modelscope-blend/onnx"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        acquire(args.source, FILES)
    card = export_model(args.source, args.output)
    print(json.dumps({key: card[key] for key in ("filename", "bytes", "sha256", "export_checks")}))
