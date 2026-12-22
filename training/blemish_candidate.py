"""Pinned ModelScope detector acquisition, ONNX export and local proposal inference."""
import argparse
import json
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort

from beautystudio.model_store import ROOT, digest
from beautystudio.blemish_proposals import BlemishCandidate as BlemishCandidate

MODEL_ID = "iic/cv_unet_skin_retouching_torch"
REVISION = "v1.0.4"
SOURCE_CARD = "https://www.modelscope.cn/models/" + MODEL_ID
DOWNLOAD = "https://www.modelscope.cn/api/v1/models/" + MODEL_ID + "/repo?Revision=" + REVISION + "&FilePath="
FILES = {
    "joint_20210926.pth": (227618450, "c9e1388b19d9334c90db08308c86de208f535920ee381ae8a9cb63484a78351a"),
    "README.md": (5017, "c48fae6c29d05c065867b830b7393d6e60a32fae875726b7e8d2c4e7258512b9"),
}
ARCHITECTURE = "modelscope-detection-unet-proposal-v1"


def acquire(directory, artifacts=FILES):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (size, checksum) in artifacts.items():
        path = directory / name
        if path.exists():
            if path.stat().st_size != size or digest(path) != checksum:
                raise ValueError("Changed local model file; use a new directory.")
            continue
        temporary = path.with_suffix(path.suffix + ".part")
        try:
            with urlopen(DOWNLOAD + name, timeout=60) as response, temporary.open("wb") as stream:
                total = 0
                while chunk := response.read(1024**2):
                    total += len(chunk)
                    if total > size:
                        raise ValueError("Download exceeds pinned model size.")
                    stream.write(chunk)
            if total != size or digest(temporary) != checksum:
                raise ValueError("Model download checksum mismatch.")
            temporary.rename(path)
        finally:
            temporary.unlink(missing_ok=True)
    return directory


def load_detector(directory):
    import torch

    from .blemish_network import DetectionUNet

    for name, (size, checksum) in FILES.items():
        path = directory / name
        if path.stat().st_size != size or digest(path) != checksum:
            raise ValueError("Pinned model artifact mismatch.")
    state = torch.load(directory / "joint_20210926.pth", map_location="cpu", weights_only=True)
    model = DetectionUNet().eval()
    model.load_state_dict(state["detection_net"], strict=True)
    return model


def export_model(source, destination):
    import onnx
    import torch

    from .blemish_network import ProposalNetwork

    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Export directory must be new or empty.")
    torch.set_num_threads(4)
    model = ProposalNetwork(load_detector(source)).eval()
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "blemish-proposals.onnx"
    example = torch.rand(1, 3, 137, 219) * 255
    torch.onnx.export(model, example, path, input_names=["image"], output_names=["probability"],
                      dynamic_axes={"image": {2: "height", 3: "width"},
                                    "probability": {2: "height", 3: "width"}},
                      opset_version=17, dynamo=False)
    graph = onnx.load(path)
    for index in (0, 1):
        dimension = graph.graph.output[0].type.tensor_type.shape.dim[index]
        dimension.ClearField("dim_param")
        dimension.dim_value = 1
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    differences = []
    with torch.inference_mode():
        for shape in ((137, 219), (769, 513)):
            image = np.random.default_rng(sum(shape)).integers(0, 256, (1, 3, *shape), dtype=np.uint8).astype(np.float32)
            expected = model(torch.from_numpy(image)).numpy()
            actual = session.run(None, {"image": image})[0]
            error = float(np.max(np.abs(actual - expected)))
            if error > 1e-4:
                raise ValueError(f"ONNX probability difference {error} exceeds 1e-4.")
            differences.append({"height": shape[0], "width": shape[1], "maximum_absolute_difference": error})
    card = {"format_version": 1, "architecture": ARCHITECTURE, "model_id": MODEL_ID,
            "source": SOURCE_CARD, "source_revision": REVISION,
            "source_checkpoint_sha256": FILES["joint_20210926.pth"][1],
            "source_card_sha256": FILES["README.md"][1], "filename": path.name,
            "sha256": digest(path), "bytes": path.stat().st_size,
            "license": "Apache-2.0 (publisher model card)", "copyright": "Alibaba, Inc. and its affiliates",
            "production_enabled": False, "intended_use": "annotation-proposal-only",
            "ground_truth": False, "training_performed_by_this_project": False,
            "input": "RGB float32 0..255, 1x3xHxW; resize 768x768 with align_corners=True",
            "output": "sigmoid score, nearest resize to HxW; not a calibrated defect probability",
            "export_checks": differences,
            "limitations": ["Upstream targets include moles; predictions are not automatically correctable defects.",
                            "Full-image resize differs from upstream face-crop preprocessing.",
                            "No validation against expert defect masks or professional Beauty targets.",
                            "Model card reports FFHQ, Internet images and synthetic defects in training."]}
    (destination / "model-card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    shutil.copyfile(source / "README.md", destination / "upstream-model-card.md")
    shutil.copyfile(ROOT / "licenses/Apache-2.0.txt", destination / "Apache-2.0.txt")
    return card




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/modelscope-blemish/source"))
    parser.add_argument("--output", type=Path, default=Path("runs/modelscope-blemish/onnx"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        acquire(args.source)
    report = export_model(args.source, args.output)
    print(json.dumps({key: report[key] for key in ("filename", "bytes", "sha256", "export_checks")}))
