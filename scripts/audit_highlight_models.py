"""Compare pinned neural highlight candidates, including already-diffuse identity controls."""
import argparse
import json
import shutil
import time
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from training.data import local_path, read_rgb
from training.highlight_candidates import CANDIDATES, HighlightCandidate, acquire, file_hash, tiled_prediction


def metrics(prediction, reference):
    error = prediction.astype(np.float64) - reference
    mse = float(np.mean(error**2))
    gradient_errors = [np.diff(error, axis=axis).reshape(-1) for axis in (0, 1)]
    gradient = np.concatenate(gradient_errors)
    return {"mse": mse, "psnr_db": float(-10 * np.log10(max(mse, 1e-12))),
            "mae_255": float(np.abs(error).mean() * 255),
            "gradient_rmse_255": float(np.sqrt(np.mean(gradient**2)) * 255)}


def save_rgb(path, pixels):
    Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)).save(path)


def run(args):
    import torch

    torch.set_num_threads(4)
    if args.download:
        acquire(args.models)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new report directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.paired, args.output / "paired-manifest.json")
    paired_manifest = json.loads(args.paired.read_text(encoding="utf-8"))
    if not paired_manifest.get("samples"):
        raise ValueError("No paired test images in manifest.")
    paired = []
    for row in paired_manifest["samples"]:
        images = {}
        for kind in ("input", "target"):
            entry = row["members"][kind]
            path = local_path(args.paired.parent, entry["file"])
            if file_hash(path) != entry["sha256"]:
                raise ValueError("Paired sample checksum mismatch.")
            images[kind] = read_rgb(path)
        if images["input"].shape != images["target"].shape:
            raise ValueError("Unaligned paired sample.")
        paired.append((row, images))
    portraits = []
    if args.portraits:
        manifest = json.loads(args.portraits.read_text(encoding="utf-8"))
        for row in manifest["samples"]:
            path = local_path(args.portraits.parent, row["image"])
            if file_hash(path) != row["image_sha256"]:
                raise ValueError("Portrait checksum mismatch.")
            portraits.append((row, path))
        for name in (manifest["dataset"]["license_file"], "ATTRIBUTION.txt"):
            shutil.copyfile(local_path(args.portraits.parent, name), args.output / Path(name).name)
    report = {"protocol": "highlight-candidate-audit-v1", "production_enabled": False,
              "tile_size": 256, "overlap": .5, "spatial_scale": "native; no resize",
              "paired_source": paired_manifest["source_card"], "paired_dataset_version": 2,
              "paired_selection": paired_manifest["selection_protocol"],
              "paired_manifest_sha256": file_hash(args.paired), "paired_count": len(paired),
              "portrait_count": len(portraits), "models": {}, "paired": [], "portraits": [],
              "limitations": ["Small published benchmark subset, not an independent Beauty test.",
                              "Tiling changes global attention context; not reproduction of paper scores.",
                              "Diffuse reference images may contain acquisition/estimation errors.",
                              "SCIN portraits have no diffuse targets or expert highlight masks.",
                              "Image gradients are not measurements of pore preservation.",
                              "No model training, no Photoshop registration, no production approval."]}
    for row, images in paired:
        folder = args.output / row["id"]
        folder.mkdir()
        source, target = images["input"] / 255., images["target"] / 255.
        save_rgb(folder / "input.png", source)
        save_rgb(folder / "target.png", target)
        report["paired"].append({"id": row["id"], "subset": row["source_subset"],
                                 "width": source.shape[1], "height": source.shape[0],
                                 "before": metrics(source, target), "predictions": {}})
    for row, path in portraits:
        folder = args.output / row["id"]
        folder.mkdir()
        shutil.copyfile(path, folder / "input.png")
        report["portraits"].append({"id": row["id"], "ground_truth_available": False,
                                   "source_sha256": row["image_sha256"], "predictions": {}})
    for identifier, info in CANDIDATES.items():
        candidate = HighlightCandidate(identifier, args.models, args.device)
        shutil.copyfile(args.models / identifier / "LICENSE", args.output / f"{identifier}-LICENSE.txt")
        model_report = {"source": info["source"], "commit": info["commit"], "copyright": info["copyright"],
                        "weight_sha256": info["files"]["model.pth"][1],
                        "parameters": candidate.parameter_count, "device": candidate.device,
                        "adaptations": "native 256px tiles; half overlap; reflected edge pad; Hann blend; clip 0..1"}
        try:
            # Cross-device agreement is a numerical check on one exact tile, not a quality score.
            rng = np.random.default_rng(20261221)
            check_tile = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
            predicted = candidate.predict(check_tile)
            cpu = HighlightCandidate(identifier, args.models, "cpu")
            cpu_result = cpu.predict(check_tile)
            cpu.close()
            maximum = float(np.abs(predicted - cpu_result).max())
            if maximum > 1e-3:
                raise ValueError("CPU/CUDA difference exceeds the numerical check tolerance.")
            model_report["cpu_cuda_max_absolute_error"] = maximum
            sums = defaultdict(list)
            for record, (row, images) in zip(report["paired"], paired, strict=True):
                started = time.perf_counter()
                prediction = tiled_prediction(candidate.predict, images["input"])
                identity = tiled_prediction(candidate.predict, images["target"])
                target = images["target"].astype(np.float32) / 255
                quality, unwanted = metrics(prediction, target), metrics(identity, target)
                record["predictions"][identifier] = {"target_error": quality, "identity_error": unwanted,
                                                       "seconds": time.perf_counter() - started}
                save_rgb(args.output / row["id"] / f"{identifier}.png", prediction)
                save_rgb(args.output / row["id"] / f"{identifier}-identity.png", identity)
                sums["target_mae_255"].append(quality["mae_255"])
                sums["identity_mae_255"].append(unwanted["mae_255"])
                sums["psnr_db"].append(quality["psnr_db"])
                print(f"{identifier}: paired {row['id']}", flush=True)
            model_report["macro_average"] = {key: float(np.mean(values)) for key, values in sums.items()}
            model_report["identity_worst_mae_255"] = max(sums["identity_mae_255"])
            model_report["pairs_improved_mae"] = sum(
                row["predictions"][identifier]["target_error"]["mae_255"] < row["before"]["mae_255"]
                for row in report["paired"])
            for record, (row, path) in zip(report["portraits"], portraits, strict=True):
                source = read_rgb(path)
                started = time.perf_counter()
                prediction = tiled_prediction(candidate.predict, source)
                difference = prediction - source.astype(np.float32) / 255
                record["predictions"][identifier] = {
                    "mean_abs_change_255": float(np.abs(difference).mean() * 255),
                    "mean_channel_change_255": (difference.mean(axis=(0, 1)) * 255).tolist(),
                    "seconds": time.perf_counter() - started}
                save_rgb(args.output / row["id"] / f"{identifier}.png", prediction)
                print(f"{identifier}: portrait {row['id']}", flush=True)
            model_report.update(device=candidate.device, fallback=candidate.fallback)
            report["models"][identifier] = model_report
        finally:
            candidate.close()
        (args.output / "report.partial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_html(args.output, report)
    print(json.dumps({"models": report["models"], "paired_count": len(paired),
                      "portrait_count": len(portraits)}, indent=2))


def write_html(output, report):
    html = ['''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Mattifier — сравнение нейросетей</title><style>
body{background:#171b22;color:#e5e9f0;font:15px/1.5 system-ui;margin:28px}main{max-width:1600px;margin:auto}
section{padding:18px 0;border-bottom:1px solid #455265}.images{display:flex;gap:12px;align-items:flex-start}
figure{margin:0;flex:1;min-width:0}img{max-width:100%;height:auto}figcaption{color:#c1cedd;margin-bottom:8px}
summary{cursor:pointer}a{color:#9edce4}.muted{color:#a7b3c4}table{border-collapse:collapse}td,th{padding:6px 12px;border:1px solid #455265}
</style><main><h1>Mattifier · проверка сторонних нейросетей</h1>
<p>Исследовательское сравнение. Эти модели не включены в Photoshop. Все изображения обработаны в исходном масштабе тайлами 256 px, без геометрического увеличения.</p>
<p>Контроль «готовый эталон → модель» показывает нежелательные изменения уже диффузного изображения. SCIN не содержит эталонов удаления блика; изменение кожи на нём не является доказательством улучшения.</p>''']
    html.append("<h2>Пары из опубликованного benchmark</h2>")
    for row in report["paired"]:
        identifier = escape(row["id"])
        html.append(f"<section><h3>{identifier} · {escape(row['subset'])} · {row['width']} × {row['height']}</h3>")
        html.append("<div class='images'>")
        for name, title in (("input", "Исходник"), ("target", "Диффузный эталон"),
                            ("srnet", "SRNet"), ("dhan", "DHAN-SHR")):
            html.append(f"<figure><figcaption>{title}</figcaption><img loading='lazy' src='{identifier}/{name}.png'></figure>")
        html.append("</div><table><tr><th>Модель</th><th>MAE до</th><th>MAE после</th><th>Лишнее изменение эталона</th></tr>")
        for key in CANDIDATES:
            pred = row["predictions"][key]
            html.append(f"<tr><td>{key}</td><td>{row['before']['mae_255']:.3f}</td>"
                        f"<td>{pred['target_error']['mae_255']:.3f}</td><td>{pred['identity_error']['mae_255']:.3f}</td></tr>")
        html.append("</table><details><summary>Посмотреть изменение готового эталона</summary><div class='images'>")
        for name in ("target", "srnet-identity", "dhan-identity"):
            html.append(f"<figure><figcaption>{name}</figcaption><img loading='lazy' src='{identifier}/{name}.png'></figure>")
        html.append("</div></details></section>")
    if report["portraits"]:
        html.append("<h2>SCIN · визуальный просмотр без эталона</h2><p>Google Research и добровольцы SCIN. "
                    "Локальные адаптации для анализа; <a href='SCIN.txt'>SCIN Data Use License</a>, "
                    "<a href='ATTRIBUTION.txt'>атрибуция</a>. Диагнозы и личности не определяются.</p>")
    for row in report["portraits"]:
        identifier = escape(row["id"])
        html.append(f"<section><h3>{identifier}</h3><div class='images'>")
        for name in ("input", "srnet", "dhan"):
            html.append(f"<figure><figcaption>{name}</figcaption><img loading='lazy' src='{identifier}/{name}.png'></figure>")
        html.append("</div></section>")
    html.append("<p>SRNet: Huang Zhengzhi, MIT — <a href='srnet-LICENSE.txt'>лицензия</a>. "
                "DHAN-SHR: Nick Chen и авторы, MIT — <a href='dhan-LICENSE.txt'>лицензия</a>. "
                "Графики сохранены без дообучения; адаптация запуска и сравнение — BEAUTY STUDIO AI.</p></main></html>")
    (output / "index.html").write_text("".join(html), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runs/highlight-audit-models"))
    parser.add_argument("--download", action="store_true", help="Download fixed model sources/weights/licenses")
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--portraits", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    run(parser.parse_args())
