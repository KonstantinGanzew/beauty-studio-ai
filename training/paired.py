"""Train/export/evaluate isolated photometric research candidates."""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.nn import functional as F

from beautystudio.model_store import digest
from beautystudio.photometric import CHANNELS, DEFAULT_LIMIT, field_contract

from .field_inference import FieldCandidate, evaluate_fields
from .field_network import create_field_model, render_linear, srgb_to_linear
from .license_assets import copy_license_assets as copy_license_assets
from .paired_data import PairCache, validate_pairs
from .paired_review import write_review
from .train import save_checkpoint


def pair_crop(source, target, editable, protected, size, rng):
    height, width = editable.shape
    y = int(rng.integers(max(1, height - size + 1)))
    x = int(rng.integers(max(1, width - size + 1)))
    if editable.any():
        points = np.argwhere(editable)
        py, px = points[int(rng.integers(len(points)))]
        y = int(np.clip(py - size // 2, 0, max(0, height - size)))
        x = int(np.clip(px - size // 2, 0, max(0, width - size)))
    arrays = []
    for array in (source, target, editable & ~protected):
        array = array[y:y + size, x:x + size]
        padding = ((0, size - array.shape[0]), (0, size - array.shape[1]))
        array = np.pad(array, (*padding, (0, 0)) if array.ndim == 3 else padding,
                       mode="edge" if array.ndim == 3 else "constant")
        arrays.append(array)
    if rng.random() < .5:
        arrays = [array[:, ::-1] for array in arrays]
    source, target, mask = arrays
    inputs = np.concatenate((source.astype(np.float32) / 255, mask[..., None]), axis=-1)
    return (torch.from_numpy(np.ascontiguousarray(inputs.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(target.transpose(2, 0, 1))).float() / 255)


def features(rgb, module):
    if module == "mattifier":
        return rgb
    if module == "dodge_burn":
        weights = rgb.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)
        return torch.log2((rgb * weights).sum(dim=1, keepdim=True) + .001)
    return torch.log2((rgb[:, [0, 2]] + .001) / (rgb[:, 1:2] + .001))


def field_loss(inputs, target, fields, module, smoothness, balance_changes=False):
    rendered = render_linear(srgb_to_linear(inputs[:, :3]), fields, module)
    error = F.smooth_l1_loss(features(rendered, module), features(srgb_to_linear(target), module),
                             reduction="none", beta=.02)
    mask = inputs[:, 3:4]
    fidelity = (error * mask).sum() / (mask.sum() * error.shape[1]).clamp_min(1)
    if balance_changes:
        # Targets affect the training loss only; inference receives source RGB and its skin mask.
        change = (features(srgb_to_linear(inputs[:, :3]), module)
                  - features(srgb_to_linear(target), module)).abs().amax(dim=1, keepdim=True) > .005
        per_pixel = error.mean(dim=1, keepdim=True)
        terms, present = [], []
        for region in (change, ~change):
            weight = region * mask
            counts = weight.sum(dim=(1, 2, 3))
            terms.append((per_pixel * weight).sum(dim=(1, 2, 3)) / counts.clamp_min(1))
            present.append(counts > 0)
        fidelity = ((terms[0] + terms[1]) / (present[0].float() + present[1].float()).clamp_min(1)).mean()
    variation = ((fields[..., 1:, :] - fields[..., :-1, :]).abs().mean()
                 + (fields[..., :, 1:] - fields[..., :, :-1]).abs().mean())
    return fidelity + smoothness * variation


def supervised_field_loss(inputs, target, fields, module, limit, smoothness):
    """Direct log-domain field supervision from aligned pairs; targets never enter inference.

    Low-light/clipped pixels cannot reliably define inverse gains. Their weights
    are zero, including at the coarse grid; no replacement photograph is learned.
    Averages use valid-pixel counts so excluded pixels cannot dilute the target.
    """
    if module not in ("skin_tone", "dodge_burn") or not 0 < limit <= 1:
        raise ValueError("Direct field supervision supports Skin Tone and Dodge & Burn.")
    source = srgb_to_linear(inputs[:, :3])
    reference = srgb_to_linear(target)
    valid = (source.amax(dim=1, keepdim=True) < .98) & (reference.amax(dim=1, keepdim=True) < .98)
    if module == "dodge_burn":
        weights = source.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)
        original = (source * weights).sum(dim=1, keepdim=True)
        desired = (reference * weights).sum(dim=1, keepdim=True)
        valid = valid & (original > .003) & (desired > .003)
        exact = torch.log2(desired.clamp_min(.001) / original.clamp_min(.001))
    else:
        valid = valid & (source.amin(dim=1, keepdim=True) > .003) & (reference.amin(dim=1, keepdim=True) > .003)
        original, desired = source.clamp_min(.001), reference.clamp_min(.001)
        exact = (torch.log2(desired[:, [0, 2]] / desired[:, 1:2])
                 - torch.log2(original[:, [0, 2]] / original[:, 1:2]))
    weight = valid * inputs[:, 3:4]
    counts = F.avg_pool2d(weight, 8)
    coarse = F.avg_pool2d(exact * weight, 8) / counts.clamp_min(1e-8)
    error = ((fields - coarse) / limit).square().mean(dim=1, keepdim=True)
    change = coarse.abs().amax(dim=1, keepdim=True) > .005
    terms, present = [], []
    for region in (change, ~change):
        region_weight = region * counts
        count = region_weight.sum(dim=(1, 2, 3))
        terms.append((error * region_weight).sum(dim=(1, 2, 3)) / count.clamp_min(1e-8))
        present.append(count > 0)
    fidelity = ((terms[0] + terms[1]) / (present[0].float() + present[1].float()).clamp_min(1)).mean()
    variation = ((fields[..., 1:, :] - fields[..., :-1, :]).abs().mean()
                 + (fields[..., :, 1:] - fields[..., :, :-1]).abs().mean()) / limit
    return fidelity + smoothness * variation


def validation_diverged(validation, completed_epochs, maximum_ratio):
    """Optional predeclared training guard; never relaxes the quality criterion."""
    if maximum_ratio is None or completed_epochs < 3:
        return False
    before, after = validation['target_error_before'], validation['target_error_after']
    return after > maximum_ratio * max(before, 1e-4)


def train(args):
    maximum_ratio = getattr(args, 'max_validation_ratio', None)
    if maximum_ratio is not None and (not np.isfinite(maximum_ratio) or maximum_ratio <= 1):
        raise ValueError('Maximum validation error ratio must be finite and greater than one.')
    data, audit = validate_pairs(args.manifest)
    module = data["task"]
    limit = args.limit if args.limit is not None else DEFAULT_LIMIT[module]
    if args.tile < 32 or args.tile > 512 or args.tile % 8:
        raise ValueError("Tile must be a multiple of 8 between 32 and 512.")
    if min(args.epochs, args.steps, args.batch_size, args.threads) < 1:
        raise ValueError("Epochs, steps, batch size and threads must be positive.")
    if (not np.isfinite([limit, args.lr, args.smoothness]).all()
            or not 0 < limit <= 1 or args.lr <= 0 or args.smoothness < 0):
        raise ValueError("Invalid field limits or training parameters.")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA training needs a compatible PyTorch build and GPU.")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    blend_source = getattr(args, "blend_backbone", None)
    local_contrast = getattr(args, "local_contrast", False)
    if sum(bool(value) for value in (getattr(args, "context", False), getattr(args, "pyramid", False), local_contrast, blend_source)) > 1:
        raise ValueError("Choose one field architecture.")
    architecture = ("retouch-field-blend-transfer-v1" if blend_source else
                    "retouch-field-local-contrast-v4" if local_contrast else
                    "retouch-field-pyramid-v3" if getattr(args, "pyramid", False) else
                    "retouch-field-context-v2" if getattr(args, "context", False) else "retouch-field-v1")
    balanced = getattr(args, "loss", "uniform") == "balanced"
    direct = getattr(args, "loss", "uniform") == "field"
    response = getattr(args, "loss", "uniform") == "response"
    if (direct or response) and module not in ("skin_tone", "dodge_burn"):
        raise ValueError("Direct field supervision is only defined for color/exposure.")
    model = create_field_model(architecture, module, limit=limit).to(device)
    pretrained = None
    if blend_source:
        if args.tile % 16:
            raise ValueError("Blend transfer requires a tile divisible by 16.")
        from .blend_candidate import FILES, load_generator
        original = load_generator(blend_source)
        model.backbone.load_state_dict(original.state_dict(), strict=True)
        del original
        pretrained = {"model_id": "iic/cv_unet_skin_retouching_torch", "revision": "v1.0.4",
                      "checkpoint_sha256": FILES["pytorch_model.pt"][1],
                      "license": "Apache-2.0 (publisher card)", "backbone_frozen": True,
                      "source": "https://www.modelscope.cn/models/iic/cv_unet_skin_retouching_torch"}
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.lr)
    settings = {key: getattr(args, key) for key in ("tile", "steps", "batch_size", "seed", "lr", "smoothness")}
    settings.update({"limit": limit, "module": module})
    if maximum_ratio is not None:
        settings['max_validation_error_ratio'] = maximum_ratio
    if pretrained:
        settings["pretrained_backbone_sha256"] = pretrained["checkpoint_sha256"]
    if balanced:
        settings["loss"] = "balanced-changed-unchanged-v1"
    elif direct:
        settings["loss"] = "direct-photometric-field-v1"
    elif response:
        settings["loss"] = "paired-field-response-plus-identity-v1"
    first_epoch, best_error, history = 0, float("inf"), []
    if args.resume:
        if args.resume.resolve().parent != args.output.resolve() or not (args.output / "best.pt").is_file():
            raise ValueError("Resume in the original run folder with best.pt and last.pt.")
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (saved.get("architecture") != architecture or saved["settings"] != settings
                or saved["data_audit"]["fingerprint"] != audit["fingerprint"]):
            raise ValueError("Resume requires identical task, settings and dataset.")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        first_epoch, best_error, history = saved["epoch"] + 1, saved["best_error"], saved["history"]
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new empty run folder or resume the original run.")
    if args.epochs <= first_epoch:
        raise ValueError("Requested total epochs must exceed the checkpoint epoch.")
    args.output.mkdir(parents=True, exist_ok=True)
    copy_license_assets(data["dataset"], args.manifest.resolve().parent, args.output)
    if pretrained:
        from beautystudio.model_store import ROOT
        shutil.copyfile(ROOT / "licenses/Apache-2.0.txt", args.output / "Apache-2.0.txt")
        shutil.copyfile(blend_source / "README.md", args.output / "upstream-model-card.md")
    (args.output / "data-audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = [row for row in data["samples"] if row["split"] == "train"]
    root = args.manifest.resolve().parent
    cache = PairCache(root, getattr(args, "cache_mib", 256))
    for epoch in range(first_epoch, args.epochs):
        rng = np.random.default_rng(args.seed + epoch)
        model.train()
        losses = []
        for _ in range(args.steps):
            batch = [pair_crop(*cache.read(rows[int(rng.integers(len(rows)))]), args.tile, rng)
                     for _ in range(args.batch_size)]
            inputs = torch.stack([pair[0] for pair in batch]).to(device)
            target = torch.stack([pair[1] for pair in batch]).to(device)
            optimizer.zero_grad(set_to_none=True)
            fields = model(inputs)
            if response:
                reference_inputs = torch.cat((target, inputs[:, 3:4]), dim=1)
                baseline = model(reference_inputs)
                loss = (supervised_field_loss(inputs, target, fields - baseline, module, limit, args.smoothness)
                        + supervised_field_loss(reference_inputs, target, baseline, module, limit, args.smoothness))
            else:
                loss = (supervised_field_loss(inputs, target, fields, module, limit, args.smoothness) if direct
                        else field_loss(inputs, target, fields, module, args.smoothness, balanced))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite field loss; checkpoint not updated.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            validation = evaluate_fields(lambda x: model(torch.from_numpy(x).to(device)).cpu().numpy(),
                                         data, root, "validation", args.tile, limit)
        score = validation["target_error_after"]
        improved = score < best_error
        best_error = min(best_error, score)
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(losses)), "validation": validation})
        payload = {"format_version": 1, "architecture": architecture, "width": 16,
                   "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "settings": settings, "epoch": epoch, "best_error": best_error, "history": history,
                   "data_audit": audit, "torch_version": str(torch.__version__), "device": str(device),
                   "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                   "quality_status": "unvalidated-research-candidate"}
        if pretrained:
            payload["pretrained"] = pretrained
        save_checkpoint(args.output / "last.pt", payload)
        if improved:
            save_checkpoint(args.output / "best.pt", payload)
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps({"epoch": epoch + 1, "training_loss": history[-1]["training_loss"],
                          "validation_before": validation["target_error_before"], "validation_after": score}), flush=True)
        if validation_diverged(validation, epoch + 1, maximum_ratio):
            termination = {'status': 'stopped-after-divergence', 'planned_epochs': args.epochs,
                           'epochs_completed': epoch + 1, 'maximum_validation_error_ratio': maximum_ratio,
                           'validation_before': validation['target_error_before'], 'validation_after': score,
                           'test_inference_used': False,
                           'reason': 'Validation error exceeded the configured ratio after the first two epochs.'}
            (args.output / 'termination.json').write_text(json.dumps(termination, indent=2), encoding='utf-8')
            raise RuntimeError('Training stopped after validation divergence; completed checkpoints and history retained.')
    return args.output / "best.pt"


def export(args):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("architecture") not in ("retouch-field-v1", "retouch-field-context-v2", "retouch-field-pyramid-v3", "retouch-field-blend-transfer-v1", "retouch-field-local-contrast-v4"):
        raise ValueError("Not a retouch-field checkpoint.")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Export output must be new or empty.")
    args.output.mkdir(parents=True, exist_ok=True)
    copy_license_assets(saved["data_audit"]["dataset"], args.checkpoint.resolve().parent, args.output)
    if saved.get("pretrained"):
        for name in ("Apache-2.0.txt", "upstream-model-card.md"):
            shutil.copyfile(args.checkpoint.parent / name, args.output / name)
    settings = saved["settings"]
    module, tile, limit = settings["module"], settings["tile"], settings["limit"]
    model = create_field_model(saved["architecture"], module, saved["width"], limit)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    inputs = np.random.default_rng(2026).random((1, 4, tile, tile), dtype=np.float32)
    inputs[:, 3] = inputs[:, 3] >= .5
    destination = args.output / "retouch-field.onnx"
    torch.onnx.export(model, torch.from_numpy(inputs), str(destination), opset_version=17,
                      input_names=["image"], output_names=["fields"], dynamo=False)
    onnx.checker.check_model(onnx.load(destination))
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": inputs})[0]
    with torch.inference_mode():
        expected = model(torch.from_numpy(inputs)).numpy()
    error = float(np.abs(actual - expected).max())
    if not np.isfinite(actual).all() or error > 1e-5:
        raise ValueError(f"Field ONNX equivalence failed: {error}")
    limit_key, units, channels, renderer = field_contract(module)
    card = {"format_version": 1, "architecture": saved["architecture"], "module": module,
            "filename": destination.name, "sha256": digest(destination), "bytes": destination.stat().st_size,
            "tile_size": tile, limit_key: limit, "input": "NCHW float32 sRGB [0,1] + editable mask [0,1]",
            "output": {"shape": [1, CHANNELS[module], tile // 8, tile // 8], "units": units, "channels": channels},
            "renderer": renderer, "onnx_max_absolute_error": error,
            "training_epoch": saved["epoch"] + 1, "training_device": saved["device"],
            "training_loss": saved["settings"].get("loss", "uniform"),
            "training_device_name": saved["device_name"], "torch_version": saved["torch_version"],
            "data_audit": saved["data_audit"], "validation": saved["history"][-1]["validation"],
            "beats_validation_identity_baseline": (saved["history"][-1]["validation"]["target_error_after"]
                                                     < saved["history"][-1]["validation"]["target_error_before"]),
            "quality_status": "unvalidated-research-candidate", "production_enabled": False,
            "limitations": ["Not registered in the Photoshop service.",
                            "Coarse tile fields do not establish full-image tone consistency or pore preservation."]}
    if saved.get("pretrained"):
        card["pretrained"] = saved["pretrained"]
    (args.output / "model-card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"model": str(destination), "onnx_max_absolute_error": error}))
    return card


def evaluate(args):
    if not 0 <= args.max_images <= 100:
        raise ValueError("--max-images must be between 0 and 100.")
    candidate = FieldCandidate(args.model_dir, args.device)
    data, audit = candidate.dataset(args.manifest)
    report = evaluate_fields(candidate.predict, data, args.manifest.resolve().parent, args.split,
                             candidate.tile, candidate.limit, args.output, args.max_images)
    report.update({"model_sha256": candidate.card["sha256"], "data_audit": audit,
                   "providers": candidate.session.get_providers(), "fallback": candidate.fallback})
    copy_license_assets(data["dataset"], args.manifest.resolve().parent, args.output)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_review(args.output, report)
    print(json.dumps({key: report[key] for key in ("task", "split", "target_error_before", "target_error_after",
                                                 "outside_max_rgb_error", "protected_max_rgb_error", "providers")}))
    return report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validator = commands.add_parser("validate")
    validator.add_argument("manifest", type=Path)
    trainer = commands.add_parser("train")
    trainer.add_argument("manifest", type=Path)
    trainer.add_argument("--output", type=Path, required=True)
    trainer.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    trainer.add_argument("--epochs", type=int, default=30)
    trainer.add_argument("--steps", type=int, default=128)
    trainer.add_argument("--batch-size", type=int, default=4)
    trainer.add_argument("--tile", type=int, default=256)
    trainer.add_argument("--threads", type=int, default=4)
    trainer.add_argument("--cache-mib", type=int, default=256)
    trainer.add_argument("--context", action="store_true", help="Use the context-v2 CNN with dilated spatial blocks.")
    trainer.add_argument("--pyramid", action="store_true", help="Use the pyramid-v3 CNN with multiscale photometric features.")
    trainer.add_argument("--local-contrast", action="store_true", help="Use the local-contrast-v4 CNN with masked multi-scale analysis features.")
    trainer.add_argument("--blend-backbone", type=Path, help="Pinned ModelScope blend checkpoint folder; freeze its features and train a new field head.")
    trainer.add_argument("--loss", choices=["uniform", "balanced", "field", "response"], default="uniform")
    trainer.add_argument("--seed", type=int, default=42)
    trainer.add_argument("--lr", type=float, default=.0003)
    trainer.add_argument("--smoothness", type=float, default=.02)
    trainer.add_argument("--limit", type=float)
    trainer.add_argument("--resume", type=Path)
    trainer.add_argument("--max-validation-ratio", type=float,
                         help="Stop after epoch 3+ if validation error exceeds this multiple of the identity baseline; retain checkpoints.")
    exporter = commands.add_parser("export")
    exporter.add_argument("checkpoint", type=Path)
    exporter.add_argument("--output", type=Path, required=True)
    evaluator = commands.add_parser("evaluate")
    evaluator.add_argument("manifest", type=Path)
    evaluator.add_argument("--model-dir", type=Path, required=True)
    evaluator.add_argument("--split", choices=["validation", "test"], default="test")
    evaluator.add_argument("--output", type=Path, required=True)
    evaluator.add_argument("--max-images", type=int, default=12)
    evaluator.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    args = parser.parse_args()
    if args.command == "validate":
        print(json.dumps(validate_pairs(args.manifest)[1], indent=2, ensure_ascii=False))
    elif args.command == "train":
        train(args)
    elif args.command == "export":
        export(args)
    elif args.command == "evaluate":
        evaluate(args)


if __name__ == "__main__":
    main()
