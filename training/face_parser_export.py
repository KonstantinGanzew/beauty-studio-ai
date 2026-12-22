"""Convert the pinned EasyPortrait checkpoint to local ONNX without executing its config."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from beautystudio.model_store import digest
from .face_parser_network import EasyPortraitFPN

CHECKPOINT_SHA256 = "3543661ad51e08fe49c2f202fafc39d99d1a1c78e9de033c67b532ee5401ef40"
CHECKPOINT_URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/easyportrait/experiments/models/fpn-fp-1024.pth"
CLASSES = ("background", "skin", "left brow", "right brow", "left eye", "right eye", "lips", "teeth")
MEAN = [143.55267075, 132.96705975, 126.94924335]
STD = [60.2625333, 60.32740275, 59.30988645]


def load_checkpoint(path):
    if digest(path) != CHECKPOINT_SHA256:
        raise ValueError("Not the reviewed EasyPortrait checkpoint: checksum mismatch.")
    known = {"numpy.dtype", "numpy.core.multiarray.scalar"}
    if not set(torch.serialization.get_unsafe_globals_in_checkpoint(path)) <= known:
        raise ValueError("Unexpected serialized globals.")
    # Metadata contains NumPy scalars. No arbitrary Python/config execution is allowed.
    with torch.serialization.safe_globals([(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                                          np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType]):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint.get("meta", {}).get("CLASSES", ())) != CLASSES:
        raise ValueError("Unexpected source classes.")
    model = EasyPortraitFPN().eval()
    state = checkpoint["state_dict"]
    if len(state) != 390 or not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Invalid source tensors.")
    model.load_state_dict(state, strict=True)
    return model, checkpoint["meta"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Export directory must be new or empty.")
    torch.set_num_threads(4)
    model, meta = load_checkpoint(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "easyportrait-fpn-1024.onnx"
    inputs = np.random.default_rng(42).uniform(-2, 2, (1, 3, 1024, 1024)).astype(np.float32)
    with torch.inference_mode():
        expected = model(torch.from_numpy(inputs)).numpy()
        torch.onnx.export(model, torch.from_numpy(inputs), destination, input_names=["image"],
                          output_names=["logits"], opset_version=17, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(str(destination))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(destination), options, providers=["CPUExecutionProvider"])
    actual = session.run(["logits"], {"image": inputs})[0]
    error = float(np.abs(actual - expected).max())
    if actual.shape != (1, 8, 256, 256) or not np.isfinite(actual).all() or error > .001:
        raise ValueError(f"Torch/ONNX equivalence failed: {error}")
    card = {"format_version": 1, "architecture": "easyportrait-resnet50-v1c-fpn",
            "filename": destination.name, "sha256": digest(destination), "bytes": destination.stat().st_size,
            "checkpoint_sha256": CHECKPOINT_SHA256, "checkpoint_url": CHECKPOINT_URL,
            "input_shape": [1, 3, 1024, 1024], "output_shape": [1, 8, 256, 256], "output": "logits",
            "classes": CLASSES, "mean_rgb": MEAN, "std_rgb": STD, "input_range_before_normalization": [0, 255],
            "source_tensors_loaded_strictly": 390, "onnx_max_absolute_error": error,
            "source_mmseg_version": meta.get("mmseg_version"), "source_time": meta.get("time"),
            "source_license": "EasyPortrait Public license with attribution and conditions reserved (custom)",
            "license_url": "https://github.com/hukenovs/easyportrait/blob/1b3d3e508813f57f585bd8943b4af9d61268d359/license/en_us.pdf",
            "production_enabled": False,
            "limitations": ["Requires held-out mask and portrait evaluation.",
                            "Torch/ONNX comparison checks this inference port, not a separately executed MMSeg installation.",
                            "Eye classes include iris and sclera; they are not vessel or sclera labels."]}
    (args.output / "model-card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps({key: card[key] for key in ("filename", "bytes", "sha256", "onnx_max_absolute_error")}))


if __name__ == "__main__":
    main()
