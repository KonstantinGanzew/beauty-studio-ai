"""Export research weights with numerical verification and explicit provenance."""
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from beautystudio.model_store import digest

from .candidate import Candidate
from .network import DefectUNet
from .metrics import evaluate


def export(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "defect-unet-v1":
        raise ValueError("Unsupported training checkpoint.")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Export directory must be new or empty.")
    args.output.mkdir(parents=True, exist_ok=True)
    model = DefectUNet(checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    tile = checkpoint["settings"]["tile"]
    rng = np.random.default_rng(2026)
    image = rng.random((1, 3, tile, tile), dtype=np.float32)
    destination = args.output / "defect-detector.onnx"
    torch.onnx.export(model, torch.from_numpy(image), str(destination), opset_version=17,
                      input_names=["image"], output_names=["logits"], dynamo=False)
    onnx.checker.check_model(onnx.load(destination))
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(torch.from_numpy(image)).numpy()
    actual = session.run(None, {"image": image})[0]
    max_error = float(np.abs(expected - actual).max())
    if not np.isfinite(actual).all() or max_error > 1e-4:
        raise ValueError(f"ONNX numerical equivalence failed: {max_error}")
    card = {"format_version": 1, "id": "beautystudio-defect-candidate", "architecture": "defect-unet-v1",
            "filename": destination.name, "sha256": digest(destination), "bytes": destination.stat().st_size,
            "input": {"name": "image", "shape": [1, 3, tile, tile], "dtype": "float32",
                      "color": "sRGB RGB", "range": [0, 1], "normalization": "uint8 / 255; no resize"},
            "output": {"name": "logits", "shape": [1, 1, tile, tile], "activation": "sigmoid",
                       "class": "temporary skin defect", "threshold": 0.5},
            "onnx_max_absolute_error": max_error, "training_epoch": checkpoint["epoch"] + 1,
            "training_device": checkpoint.get("device", "not-recorded"),
            "training_device_name": checkpoint.get("device_name", "not-recorded"),
            "torch_version": checkpoint["torch_version"],
            "data_audit": checkpoint["data_audit"], "validation": checkpoint["history"][-1]["validation"],
            "quality_status": "unvalidated-research-candidate", "production_enabled": False,
            "limitations": ["Not registered in the Photoshop service.",
                            "Pixel metrics do not establish preservation of pores, identity or retouching quality."]}
    (args.output / "model-card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"export": str(destination), "onnx_max_absolute_error": max_error}))


def evaluate_export(args):
    candidate = Candidate(args.model_dir)
    data, audit = candidate.dataset(args.manifest)
    report = evaluate(candidate.predict, data, args.manifest.resolve().parent, args.split,
                      candidate.tile, args.threshold)
    report.update({"model_sha256": candidate.card["sha256"], "dataset_fingerprint": audit["fingerprint"],
                   "grouping_unit": audit["dataset"].get("grouping_unit", "subject"),
                   "data_limitations": audit["limitations"],
                   "quality_status": "evaluation-only-not-production-approval"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["pixel_aggregate"]))
