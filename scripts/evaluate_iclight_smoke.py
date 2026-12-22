"""One fixed public portrait: IC-Light execution and preservation diagnostics."""
import json
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.faces import FaceEngine, rasterize_features
from beautystudio.model_store import ROOT, digest, model_path
from scripts.download_iclight_research import CATALOG_SHA, MODEL
from training.iclight_reference import ICLightReference, foreground_on_gray

OUTPUT = ROOT / ".artifacts/iclight-smoke-v1"
SUMMARY = ROOT / "docs/results/iclight-smoke-v1.json"
PLAN = ROOT / "data/examples/iclight-smoke-plan-v1.json"


def segment(rgb):
    import mediapipe as mp

    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path("skin")),
                                         delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        output_category_mask=False, output_confidence_masks=True)
    with mp.tasks.vision.ImageSegmenter.create_from_options(options) as runner:
        result = runner.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        background = result.confidence_masks[0].numpy_view().squeeze().copy()
        skin = sum(result.confidence_masks[i].numpy_view().squeeze().copy() for i in (2, 3))
    return np.clip(1 - background, 0, 1), np.clip(skin, 0, 1)


def metrics(original, output, region):
    delta = np.abs(output.astype(np.float32) - original.astype(np.float32))
    selected = delta[region]
    return {"pixels": int(region.sum()), "mae_rgb8": float(selected.mean()),
            "max_absolute_rgb8": float(selected.max()),
            "changed_pixel_fraction": float((selected.max(1) > 0).mean())}


def gallery(images, face_box):
    width, height = 512 * len(images), 820
    panel = Image.new("RGB", (width, height), "#20252b")
    draw = ImageDraw.Draw(panel)
    for index, (name, pixels) in enumerate(images.items()):
        image = Image.fromarray(pixels)
        x = index * 512
        draw.text((x + 12, 12), name, fill="white")
        panel.paste(image, (x, 36))
        # Native pixels enlarged only in the report, never sent back to inference.
        crop = image.crop(face_box).resize((256, 256), Image.Resampling.NEAREST)
        panel.paste(crop, (x + 128, 560))
    path = OUTPUT / "comparison.png"
    panel.save(path)
    return {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": digest(path)}


def main():
    OUTPUT.mkdir(exist_ok=False)
    source = ROOT / ".artifacts/astronaut.png"
    rgb = np.asarray(Image.open(source).convert("RGB"))
    if rgb.shape != (512, 512, 3):
        raise ValueError("The fixed public portrait must remain 512x512 RGB8.")
    plan = {"protocol": "iclight-smoke-v1", "source": str(source.relative_to(ROOT)).replace("\\", "/"),
            "source_sha256": digest(source), "source_url": "https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/astronaut.png",
            "source_credit": "NASA portrait, distributed as skimage.data.astronaut; engineering use, no training.",
            "catalog_sha256": CATALOG_SHA, "steps": 25, "seed": 12345, "cfg": 2.0,
            "prompt": "portrait photograph, soft studio lighting, best quality",
            "negative_prompt": "lowres, bad anatomy, bad hands, cropped, worst quality",
            "background_source": "none", "first_pass_size": [512, 512], "second_pass_size": [512, 512],
            "second_pass_strength": 0.5, "second_pass_inference_steps": 50,
            "differences_from_upstream_demo": ["MediaPipe foreground instead of BRIA", "highres_scale=1.0 instead of UI default 1.5", "single-chunk prompts only"],
            "model_sha256": {name: digest(model_path(name)) for name in ("skin", "face_landmarks")},
            "code_sha256": {name: digest(ROOT / name) for name in ("training/iclight_reference.py", "scripts/evaluate_iclight_smoke.py")},
            "question": "Does raw image generation visibly preserve facial structure and fine detail? Pixel differences include intentional relighting; they are not a quality score.",
            "training_performed": False, "professional_reference_available": False,
            "reserved_test_images_opened": False, "production_enabled": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    network_attempts = []
    def offline(event, _args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            network_attempts.append(event)
            raise RuntimeError("Network disabled during local IC-Light evaluation.")
    sys.addaudithook(offline)
    start = time.perf_counter()
    alpha, skin = segment(rgb)
    foreground = foreground_on_gray(rgb, alpha)
    images = {"original": rgb, "foreground": foreground}
    Image.fromarray(np.rint(alpha * 255).astype(np.uint8)).save(OUTPUT / "alpha.png")
    Image.fromarray(np.rint(skin * 255).astype(np.uint8)).save(OUTPUT / "skin.png")
    face_engine = FaceEngine()
    faces = face_engine.landmarks(rgb)
    if len(faces) != 1:
        raise ValueError("The engineering portrait should have one detected face.")
    points = faces[0] * [512, 512]
    low, high = points.min(0), points.max(0)
    padding = int(np.ceil((high - low).max() * 0.1))
    face_box = [int(max(0, low[0] - padding)), int(max(0, low[1] - padding)),
                int(min(512, high[0] + padding)), int(min(512, high[1] + padding))]
    protected = rasterize_features(rgb.shape[:2], faces, .015).mask > 0
    face_engine.close()
    preprocess_seconds = time.perf_counter() - start
    load_start = time.perf_counter()
    model = ICLightReference(MODEL, device="cuda")
    import torch
    load_seconds = time.perf_counter() - load_start
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    inference_start = time.perf_counter()
    try:
        predictions = model.predict(foreground, prompt=plan["prompt"], negative=plan["negative_prompt"],
                                    steps=plan["steps"], seed=plan["seed"], cfg=plan["cfg"])
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - inference_start
        peak_vram = torch.cuda.max_memory_allocated()
    finally:
        model.close()
    images.update(predictions)
    results = {}
    try:
        for name, image in images.items():
            path = OUTPUT / (name + ".png")
            Image.fromarray(image).save(path)
            detected = face_engine.landmarks(image)
            drift = None
            if len(detected) == 1:
                distances = np.linalg.norm((detected[0] - faces[0]) * [512, 512], axis=1)
                drift = {"median_pixels": float(np.median(distances)), "p95_pixels": float(np.percentile(distances, 95)),
                         "max_pixels": float(distances.max()), "interpretation": "Landmark detector displacement, not biometric identity or texture accuracy."}
            results[name] = {"file": path.name, "sha256": digest(path), "detected_faces": len(detected),
                             "landmark_drift_from_original": drift,
                             "original_skin_region": metrics(rgb, image, skin > .7),
                             "original_feature_region": metrics(rgb, image, protected),
                             "original_foreground_region": metrics(rgb, image, alpha > .9)}
    finally:
        face_engine.close()
    shutil.copyfile(MODEL.parent / "LICENSE-APACHE-2.0.txt", OUTPUT / "IC-Light-Apache-2.0.txt")
    comparison = gallery(images, face_box)
    if digest(source) != plan["source_sha256"]:
        raise ValueError("Public input was modified.")
    report = {"completed": True, "plan_sha256": digest(PLAN), "device": "cuda", "torch_version": torch.__version__,
              "preprocess_seconds": preprocess_seconds, "load_seconds": load_seconds,
              "inference_seconds": inference_seconds, "peak_cuda_allocated_bytes": peak_vram,
              "results": results, "comparison": comparison, "network_attempts": network_attempts,
              "training_performed": False, "cpu_tested": False, "photoshop_tested": False,
              "production_enabled": False, "professional_retouching_quality_verified": False,
              "interpretation": "One public RGB8 portrait; generation and VAE reconstruction diagnostics only. No professional target, identity verifier, pore metric, or native high-resolution test."}
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"completed": True, "inference_seconds": inference_seconds,
                      "summary_sha256": digest(SUMMARY)}), flush=True)


if __name__ == "__main__":
    main()
