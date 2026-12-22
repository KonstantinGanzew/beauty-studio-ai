"""Controlled light/color perturbations: isolate learned field response from a frozen-map baseline."""
import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from beautystudio.faces import FaceEngine
from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb, srgb_to_linear
from training.blend_candidate import BlendCandidate
from training.blend_fields import expand_regions, predict_regions
from training.data import local_path, read_rgb
from training.field_inference import task_features

PROTOCOL = "blend-projection-response-v1:"


def response_ratio(before, frozen, adaptive):
    values = np.asarray([before, frozen, adaptive], dtype=np.float64)
    if not np.isfinite(values).all() or before <= 1e-4 or frozen <= 1e-4 or adaptive < 0:
        return None
    return float(adaptive / frozen)


def summarize_trials(trials):
    valid = [trial for trial in trials if trial["adaptive_vs_frozen_ratio"] is not None]
    ratio = float(np.median([trial["adaptive_vs_frozen_ratio"] for trial in valid])) if valid else None
    return {"count": len(trials), "valid_count": len(valid), "median_adaptive_vs_frozen_ratio": ratio,
            "improved_over_frozen": sum(trial["adaptive_error"] < trial["frozen_error"] for trial in valid),
            "response_check": "pass" if len(valid) >= 8 and ratio < .99 else "fail"}


def feature_error(first, second, mask, module):
    delta = task_features(srgb_to_linear(first / 255), module) - task_features(srgb_to_linear(second / 255), module)
    return float(np.abs(delta[mask]).mean())


def perturbation(source, editable, bounds, seed, module, sign):
    left, top, right, bottom = bounds
    distance = cv2.distanceTransform(editable.astype(np.uint8), cv2.DIST_L2, 5)
    candidates = np.argwhere(distance >= max(3, (bottom - top) * .02))
    if not len(candidates):
        raise ValueError("No interior skin area for a controlled perturbation.")
    rng = np.random.default_rng(seed)
    cy, cx = candidates[rng.integers(len(candidates))]
    sy = max(3, (bottom - top) * (.04 if module == "dodge_burn" else .08))
    sx = max(3, (right - left) * .08)
    yy, xx = np.ogrid[:source.shape[0], :source.shape[1]]
    blob = np.exp(-.5 * (((xx - cx) / sx)**2 + ((yy - cy) / sy)**2)).astype(np.float32)
    blob *= editable
    magnitude = np.array([.3] if module == "dodge_burn" else [.12, -.06], np.float32) * sign
    fields = blob[..., None] * magnitude
    corrupted = render_rgb(source, fields, module, editable, ~editable)
    return corrupted, (blob >= .05) & editable, {"center_xy": [int(cx), int(cy)],
                                               "sigma_xy": [sx, sy], "peak_stops": magnitude.tolist()}


def write_html(output, report):
    html = ['''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Цвет и свет — проверка реакции сети</title><style>
body{background:#171b22;color:#e5e9f0;font:15px/1.5 system-ui;margin:28px}main{max-width:1600px;margin:auto}
section{padding:18px 0;border-bottom:1px solid #455265}.images{display:flex;gap:12px;align-items:flex-start}
figure{margin:0;flex:1;min-width:0}img{max-width:100%;height:auto}a{color:#9edce4}
</style><main><h1>Цвет и свет · контролируемое возмущение</h1>
<p>Искусственные локальные изменения на реальных портретах. Это проверка реакции сети, не эталоны профессиональной ретуши.
Фотографии для этой проверки уменьшены до длинной стороны 1600 px. Маска кожи и геометрия фиксируются до добавления изменения.</p>
<p>Замороженная карта: карта исходного портрета применяется к изменённому. Новая карта: нейросеть анализирует изменённое изображение.
Сравнение с замороженной картой отделяет реакцию нейросети от действия одного и того же оператора.</p>''']
    for row in report["images"]:
        identifier = escape(row["id"])
        html.append(f"<section><h2>{identifier}</h2><div class='images'>")
        for name, title in (("source", "Исходник"), ("base-skin_tone", "Исходник → Skin Tone"),
                            ("base-dodge_burn", "Исходник → Dodge & Burn")):
            html.append(f"<figure><figcaption>{title}</figcaption><a href='{identifier}/{name}.png'>"
                        f"<img loading='lazy' src='{identifier}/{name}.png' alt='{title}'></a></figure>")
        html.append("</div>")
        for trial in row["trials"]:
            name = escape(trial["name"])
            html.append(f"<h3>{name}</h3><div class='images'>")
            for kind, title in (("corrupted", "Искусственное изменение"), ("frozen", "Замороженная карта"),
                                ("adaptive", "Карта по новому входу")):
                html.append(f"<figure><figcaption>{title}</figcaption><a href='{identifier}/{name}-{kind}.png'>"
                            f"<img loading='lazy' src='{identifier}/{name}-{kind}.png' alt='{title}'></a></figure>")
            html.append(f"</div><p>Ошибка к результату исходного портрета: замороженная карта {trial['frozen_error']:.6f}; "
                        f"новая карта {trial['adaptive_error']:.6f}. Меньше — лучше для этого искусственного изменения.</p>")
        html.append("</section>")
    html.append("<p><a href='report.json'>Полные измерения</a>. EasyPortrait: Alexander Kapitanov, Karina Kvanchiani и соавторы; "
                "локальные адаптации BEAUTY STUDIO AI. <a href='EasyPortrait-en.pdf'>Лицензия</a>. "
                "Модель Alibaba / ModelScope, <a href='Apache-2.0.txt'>Apache-2.0</a>.</p></main></html>")
    (output / "index.html").write_text("".join(html), encoding="utf-8")


def run(args):
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = sorted((row for row in data["samples"] if row["split"] == "test"),
                      key=lambda row: hashlib.sha256((PROTOCOL + row["id"]).encode()).hexdigest())[:16]
    if len(selected) != 16:
        raise ValueError("This fixed protocol requires 16 published test entries.")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new report directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("EasyPortrait-en.pdf", "EasyPortrait-ru.pdf", "Apache-2.0.txt"):
        shutil.copyfile(ROOT / "licenses" / name, args.output / name)
    candidate, faces = BlendCandidate(args.model_dir, args.device), FaceEngine()
    report = {"protocol": PROTOCOL, "model_sha256": candidate.card["sha256"],
              "source_manifest_sha256": digest(args.manifest), "selection": "first 16 test IDs by fixed SHA256 order",
              "maximum_image_side": 1600, "strength": 1., "gating": "fixed source facial-skin ground truth minus landmark protection",
              "production_enabled": False, "professional_quality_evaluated": False,
              "images": [], "skipped": [], "summary": {},
              "limitations": ["Synthetic perturbations on real photos; not real retouch before/after targets.",
                              "Face skin ground truth isolates field response; this is not end-to-end segmentation validation.",
                              "Original photos are not assumed professionally retouched or blemish-free.",
                              "Comparison target is the processed unperturbed input, with a frozen-map control.",
                              "Passing a response check does not authorize deployment or establish Beauty quality."]}
    sums = defaultdict(list)
    try:
        for index, row in enumerate(selected):
            for key, hash_key in (("image", "image_sha256"), ("annotation", "annotation_sha256")):
                if digest(local_path(args.manifest.parent, row[key])) != row[hash_key]:
                    raise ValueError("Evaluation source checksum mismatch.")
            source = read_rgb(local_path(args.manifest.parent, row["image"]))
            with Image.open(local_path(args.manifest.parent, row["annotation"])) as im:
                skin = np.array(im) == 2  # Dataset class 2 is facial skin, not body skin.
            if skin.shape != source.shape[:2]:
                raise ValueError("Unaligned facial-skin annotation.")
            scale = min(1., 1600 / max(source.shape[:2]))
            size = (round(source.shape[1] * scale), round(source.shape[0] * scale))
            source = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
            skin = cv2.resize(skin.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            protection = faces.protect(source)
            editable = skin & (protection.mask == 0)
            regions = predict_regions(candidate, source, editable, protection.regions)
            if not regions:
                report["skipped"].append({"source_id": row["id"], "reason": "no supported face crop with editable skin"})
                continue
            identifier = f"portrait-{index:02d}"
            folder = args.output / identifier
            folder.mkdir()
            Image.fromarray(source).save(folder / "source.png")
            record = {"id": identifier, "source_id": row["id"], "source_sha256": row["image_sha256"],
                      "input_scale": scale, "faces": len(regions), "trials": []}
            for module in ("skin_tone", "dodge_burn"):
                base_fields, _ = expand_regions(regions, source.shape[:2], module)
                base_result = render_rgb(source, base_fields, module, editable, ~editable)
                Image.fromarray(base_result).save(folder / f"base-{module}.png")
                for sign in (-1, 1):
                    name = f"{module}-{'negative' if sign < 0 else 'positive'}"
                    seed = int(hashlib.sha256((PROTOCOL + row["id"] + module).encode()).hexdigest()[:8], 16)
                    corrupted, support, injection = perturbation(source, editable, regions[0].bounds, seed, module, sign)
                    new_regions = predict_regions(candidate, corrupted, editable, protection.regions)
                    fields, _ = expand_regions(new_regions, source.shape[:2], module)
                    adaptive = render_rgb(corrupted, fields, module, editable, ~editable)
                    frozen = render_rgb(corrupted, base_fields, module, editable, ~editable)
                    if not np.array_equal(adaptive[~editable], source[~editable]):
                        raise ValueError("Pixels outside editable mask changed.")
                    before = feature_error(corrupted, source, support, module)
                    fixed_error = feature_error(frozen, base_result, support, module)
                    adaptive_error = feature_error(adaptive, base_result, support, module)
                    trial = {"name": name, "module": module, "sign": sign, "injection": injection,
                             "support_pixels": int(support.sum()), "before_error": before,
                             "frozen_error": fixed_error, "adaptive_error": adaptive_error,
                             "adaptive_vs_frozen_ratio": response_ratio(before, fixed_error, adaptive_error),
                             "restoration_error_to_original": feature_error(adaptive, source, support, module),
                             "outside_support_extra_rgb_change_255": float(np.abs(
                                 adaptive.astype(np.int16) - base_result.astype(np.int16))[editable & ~support].mean())
                                 if (editable & ~support).any() else None}
                    record["trials"].append(trial)
                    sums[name].append(trial)
                    for kind, image in (("corrupted", corrupted), ("adaptive", adaptive), ("frozen", frozen)):
                        Image.fromarray(image).save(folder / f"{name}-{kind}.png")
            report["images"].append(record)
            (args.output / "report.partial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Controlled response {index + 1}/16", flush=True)
        for name, trials in sums.items():
            report["summary"][name] = summarize_trials(trials)
        report["providers"], report["fallback"] = candidate.session.get_providers(), candidate.fallback
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_html(args.output, report)
        print(json.dumps(report["summary"], indent=2))
    finally:
        faces.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/local/easyportrait-teeth-v2/manifest.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("runs/modelscope-blend/onnx"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    run(parser.parse_args())
