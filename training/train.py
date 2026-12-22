"""Supervised defect segmentation and full-image, held-out pixel metrics."""
import json
import os
import random

import numpy as np
import torch
from torch.nn import functional as F

from .data import read_sample, validate_manifest
from .metrics import evaluate
from .network import DefectUNet


def tensors(image, defect, protected, size, rng):
    height, width = defect.shape
    y = int(rng.integers(max(1, height - size + 1)))
    x = int(rng.integers(max(1, width - size + 1)))
    if rng.random() < 0.5 and defect.any():
        points = np.argwhere(defect)
        py, px = points[int(rng.integers(len(points)))]
        y = int(np.clip(py - size // 2, 0, max(0, height - size)))
        x = int(np.clip(px - size // 2, 0, max(0, width - size)))
    image = image[y:y + size, x:x + size]
    masks = np.stack([defect, protected, np.ones_like(defect)])[..., y:y + size, x:x + size]
    padding = ((0, size - image.shape[0]), (0, size - image.shape[1]))
    image = np.pad(image, (*padding, (0, 0)), mode="edge")
    masks = np.pad(masks, ((0, 0), *padding), mode="constant")
    if rng.random() < 0.5:
        image, masks = image[:, ::-1], masks[:, :, ::-1]
    return (torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255,
            torch.from_numpy(masks.copy()).float())


def segmentation_loss(logits, labels, positive_weight=4.0, protected_weight=4.0):
    target, protected, valid = (labels[:, i:i + 1] for i in range(3))
    pixel_weight = (1 + target * (positive_weight - 1) + protected * protected_weight) * valid
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * pixel_weight).sum()
    bce = bce / pixel_weight.sum().clamp_min(1)
    probabilities = logits.sigmoid() * valid
    dice = 1 - (2 * (probabilities * target).sum() + 1) / (
        probabilities.sum() + target.sum() + 1)
    return bce + dice


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    data, audit = validate_manifest(args.manifest)
    if args.tile < 32 or args.tile > 512 or args.tile % 8:
        raise ValueError("tile must be a multiple of 8 between 32 and 512.")
    if min(args.epochs, args.steps, args.batch_size, args.threads) < 1:
        raise ValueError("Epochs, steps, batch size and threads must be positive.")
    if args.lr <= 0 or args.positive_weight < 1 or args.protected_weight < 0:
        raise ValueError("Invalid learning rate or loss weights.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA training needs the CUDA PyTorch build and a compatible GPU.")
    # Set before the first CUDA allocation/BLAS call; required for deterministic CUDA GEMM.
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)
    settings = {key: getattr(args, key) for key in (
        "tile", "batch_size", "seed", "lr", "positive_weight", "protected_weight", "steps")}
    model = DefectUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    first_epoch, best_score = 0, -2.0
    history = []
    if args.resume:
        if args.resume.resolve().parent != args.output.resolve() or not (args.output / "best.pt").is_file():
            raise ValueError("Resume in the original run directory containing best.pt and last.pt.")
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint["data_audit"]["fingerprint"] != audit["fingerprint"] or checkpoint["settings"] != settings:
            raise ValueError("Resume requires identical dataset content and training settings.")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_epoch, best_score = checkpoint["epoch"] + 1, checkpoint["best_score"]
        history = checkpoint["history"]
    elif args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty. Use a new folder or --resume last.pt.")
    if args.epochs <= first_epoch:
        raise ValueError("--epochs is the total desired epoch count and must exceed the checkpoint.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "data-audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    training = [row for row in data["samples"] if row["split"] == "train"]
    root = args.manifest.resolve().parent
    for epoch in range(first_epoch, args.epochs):
        # Per-epoch RNG makes resuming independent of the number of earlier crops.
        rng = np.random.default_rng(args.seed + epoch)
        model.train()
        losses = []
        for _ in range(args.steps):
            batch = [tensors(*read_sample(root, training[int(rng.integers(len(training)))]),
                             args.tile, rng) for _ in range(args.batch_size)]
            images = torch.stack([item[0] for item in batch]).to(device)
            labels = torch.stack([item[1] for item in batch]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), labels, args.positive_weight, args.protected_weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss; checkpoint not updated.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            validation = evaluate(lambda x: model(torch.from_numpy(x).to(device)).sigmoid().cpu().numpy(),
                                  data, root, "validation", args.tile)
        metrics = validation["pixel_aggregate"]
        score = metrics["dice_f1"] - metrics["protected_false_positive_rate"]
        improved = score > best_score
        best_score = max(best_score, score)
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(losses)), "validation": metrics})
        payload = {"format_version": 1, "architecture": "defect-unet-v1", "width": 24,
                   "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "epoch": epoch, "best_score": best_score, "settings": settings,
                   "data_audit": audit, "history": history, "torch_version": str(torch.__version__),
                   "device": str(device),
                   "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                   "quality_status": "unvalidated-research-candidate"}
        save_checkpoint(args.output / "last.pt", payload)
        if improved:
            save_checkpoint(args.output / "best.pt", payload)
        (args.output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(json.dumps(history[-1]), flush=True)
    return args.output / "best.pt"
