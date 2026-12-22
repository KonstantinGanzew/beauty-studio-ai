"""Evaluate the fixed DHAN specular-field adapter without approving it for Photoshop."""
import argparse
import json
import re
import shutil
import time
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.imaging import composite, feather_inside
from beautystudio.photometric import render_rgb
from scripts.audit_highlight_models import metrics
from training.data import local_path, read_rgb
from training.field_inference import predict_fields
from training.highlight_candidates import CANDIDATES, file_hash
from training.highlight_fields import DhanFieldCandidate, bound_fields


def apply(candidate, source, editable, protected, strength=.5):
    fields = predict_fields(candidate.predict, source, editable, candidate.tile, "mattifier", candidate.limit)
    bound_fields(source, fields)
    mask = feather_inside(editable.astype(np.uint8) * 255, 2)
    effect = render_rgb(source, fields, "mattifier", editable, protected)
    result = composite(source, effect, mask, strength)
    delta = result.astype(np.int16) - source.astype(np.int16)
    absolute = np.abs(delta)
    check = {"outside_max_error": int(absolute[mask == 0].max(initial=0)),
             "protected_max_error": int(absolute[protected].max(initial=0)),
             "saturated_max_error": int(absolute[source.max(axis=-1) / 255 >= .98].max(initial=0)),
             "max_brightening": int(delta.max(initial=0)),
             "changed_pixels": int(np.any(delta != 0, axis=-1).sum()),
             "mean_abs_change_255": float(absolute.mean()),
             "gradient_change_255": metrics(result / 255, source / 255)["gradient_rmse_255"]}
    if any(check[key] for key in ("outside_max_error", "protected_max_error", "saturated_max_error", "max_brightening")):
        raise ValueError("Rendering invariant failed.")
    return result, mask, check


def checked_image(root, relative, checksum):
    path = local_path(root, relative)
    if file_hash(path) != checksum:
        raise ValueError("Source image checksum mismatch.")
    return read_rgb(path)


def folder_for(output, identifier):
    if not re.fullmatch(r"(?:pair|scin)-[0-9]{3,4}", identifier):
        raise ValueError("Unexpected audit sample identifier.")
    folder = output / identifier
    folder.mkdir()
    return folder


def save(folder, name, pixels):
    Image.fromarray(pixels).save(folder / (name + ".png"))


def write_html(output, report):
    content = ['''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Mattifier — карта коррекции DHAN</title><style>
body{background:#171b22;color:#e5e9f0;font:15px/1.5 system-ui;margin:28px}main{max-width:1600px;margin:auto}
section{padding:18px 0;border-bottom:1px solid #455265}.images{display:flex;gap:12px;align-items:flex-start}
figure{margin:0;flex:1;min-width:0}img{max-width:100%;height:auto}a{color:#9edce4}
</style><main><h1>Mattifier · карта коррекции DHAN</h1>
<p>Исследовательская адаптация. Сила 50%, тайлы 256 px в исходном масштабе.
Усредняется предсказанная поправка, а не фотография. Ограничение: 0.1 линейного RGB и 20% исходного канала до смешивания.
Модуль не включён в Photoshop; качество Beauty не подтверждено.</p>
<p>У пар из benchmark маска охватывает всё изображение. У SCIN — кожу; защита глаз, бровей и рта возможна при обнаруженном лице.
SCIN не содержит эталонов удаления блика. Метрики градиентов не доказывают сохранение пор.</p>''']
    for group in ("paired", "portraits"):
        content.append(f"<h2>{'Пары и контроль готового эталона' if group == 'paired' else 'SCIN без эталона'}</h2>")
        for row in report[group]:
            identifier = escape(row["id"])
            content.append(f"<section><h3>{identifier}</h3><div class='images'>")
            columns = [("input", "Исходник"), ("result", "Карта DHAN, 50%")]
            if group == "paired":
                columns += [("target", "Диффузный эталон"), ("identity", "Обработка готового эталона")]
            else:
                columns += [("mask", "Маска коррекции"), ("protected", "Защищённые зоны")]
            for name, title in columns:
                content.append(f"<figure><figcaption>{title}</figcaption><a href='{identifier}/{name}.png'>"
                               f"<img loading='lazy' src='{identifier}/{name}.png' alt='{title}'></a></figure>")
            content.append("</div></section>")
            if group == "portraits":
                content.append(f"<p>Обнаружено лиц: {row['faces']}. "
                               + ("Защита глаз и рта не подтверждена: лицо не найдено." if not row['faces']
                                  else "Защита по ориентирам лица; точность маски требует просмотра.") + "</p>")
    content.append("<p><a href='report.json'>Полные измерения</a> · "
                   "<a href='dhan-LICENSE.txt'>DHAN-SHR: Nick Chen, MIT</a>.</p>")
    if report["portraits"]:
        content.append("<p>Google Research и добровольцы SCIN: <a href='SCIN.txt'>SCIN Data Use License</a>, "
                       "<a href='ATTRIBUTION.txt'>атрибуция</a>. Локальная адаптация для исследования.</p>")
    content.append("</main></html>")
    (output / "index.html").write_text("".join(content), encoding="utf-8")


def run(args):
    import torch

    torch.set_num_threads(4)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new report directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    paired = json.loads(args.paired.read_text(encoding="utf-8"))
    shutil.copyfile(args.paired, args.output / "paired-manifest.json")
    shutil.copyfile(args.models / "dhan/LICENSE", args.output / "dhan-LICENSE.txt")
    candidate = DhanFieldCandidate(args.models, args.device)
    skin = face = None
    report = {"protocol": "dhan-specular-field-audit-v1", "production_enabled": False,
              "professional_quality_evaluated": False, "strength": .5, "tile_size": 256,
              "source": CANDIDATES["dhan"]["source"], "adapter": candidate.card,
              "paired_manifest_sha256": file_hash(args.paired), "paired": [], "portraits": [],
              "limitations": ["Same twelve exploratory benchmark pairs used to compare raw models; not a new held-out test.",
                              "Half-overlap native tiling changes the global attention context.",
                              "Semantic masks and bounds do not prove accurate shine detection.",
                              "SCIN has no diffuse reference or expert highlight annotations.",
                              "No training, face identification, medical assessment or production approval."]}
    try:
        for row in paired["samples"]:
            source, target = [checked_image(args.paired.parent, row["members"][key]["file"],
                                           row["members"][key]["sha256"]) for key in ("input", "target")]
            if source.shape != target.shape:
                raise ValueError("Unaligned paired sample.")
            folder = folder_for(args.output, row["id"])
            editable, protected = np.ones(source.shape[:2], bool), np.zeros(source.shape[:2], bool)
            started = time.perf_counter()
            result, _, checks = apply(candidate, source, editable, protected)
            identity, _, identity_checks = apply(candidate, target, editable, protected)
            for name, pixels in (("input", source), ("target", target), ("result", result), ("identity", identity)):
                save(folder, name, pixels)
            report["paired"].append({"id": row["id"], "subset": row["source_subset"],
                                     "before": metrics(source / 255, target / 255),
                                     "after": metrics(result / 255, target / 255),
                                     "identity": metrics(identity / 255, target / 255),
                                     "checks": checks, "identity_checks": identity_checks,
                                     "seconds": time.perf_counter() - started})
            print(f"Fields: paired {row['id']}", flush=True)
        if args.portraits:
            portraits = json.loads(args.portraits.read_text(encoding="utf-8"))
            shutil.copyfile(args.portraits, args.output / "portrait-manifest.json")
            for name in (portraits["dataset"]["license_file"], "ATTRIBUTION.txt"):
                shutil.copyfile(local_path(args.portraits.parent, name), args.output / Path(name).name)
            skin, face = SkinEngine(), FaceEngine()
            for row in portraits["samples"]:
                source = checked_image(args.portraits.parent, row["image"], row["image_sha256"])
                folder = folder_for(args.output, row["id"])
                started = time.perf_counter()
                protection = face.protect(source)
                protected = protection.mask > 0
                editable = (skin.predict(source) >= .55) & ~protected
                result, mask, checks = apply(candidate, source, editable, protected)
                for name, pixels in (("input", source), ("result", result), ("mask", mask),
                                     ("protected", protection.mask)):
                    save(folder, name, pixels)
                report["portraits"].append({"id": row["id"], "source_sha256": row["image_sha256"],
                                           "ground_truth_available": False, "faces": protection.accepted,
                                           "face_search_limited": protection.search_limited,
                                           "editable_pixels": int(editable.sum()), "checks": checks,
                                           "seconds": time.perf_counter() - started})
                print(f"Fields: portrait {row['id']}", flush=True)
                (args.output / "report.partial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["providers"], report["fallback"] = candidate.providers, candidate.fallback
        report["summary"] = {key + "_macro_mae_255": float(np.mean([row[key]["mae_255"] for row in report["paired"]]))
                             for key in ("before", "after", "identity")}
        report["summary"].update(identity_worst_mae_255=max(row["identity"]["mae_255"] for row in report["paired"]),
                                 pairs_improved=sum(row["after"]["mae_255"] < row["before"]["mae_255"]
                                                    for row in report["paired"]))
        if args.raw_audit:
            report["matched_strength_comparison"] = compare_raw_audit(args.raw_audit, args.output, report)
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_html(args.output, report)
        print(json.dumps(report["summary"], indent=2))
    finally:
        candidate.close()
        if skin:
            skin.close()
        if face:
            face.close()


def compare_raw_audit(raw_root, field_root, report):
    """Match 50% strength; validate paired pixels, never compare unrelated runs."""
    raw_report = json.loads((raw_root / "report.json").read_text(encoding="utf-8"))
    if (raw_report.get("protocol") != "highlight-candidate-audit-v1"
            or raw_report["models"]["dhan"]["weight_sha256"] != report["adapter"]["sha256"]):
        raise ValueError("Raw audit uses an incompatible protocol or model.")
    rows = []
    for row in report["paired"]:
        identifier = row["id"]
        if not re.fullmatch(r"pair-[0-9]{3}", identifier):
            raise ValueError("Unexpected audit identifier.")
        source, target = [read_rgb(field_root / identifier / (kind + ".png")) for kind in ("input", "target")]
        for kind, pixels in (("input", source), ("target", target)):
            if not np.array_equal(read_rgb(raw_root / identifier / (kind + ".png")), pixels):
                raise ValueError("Raw and field audits use different source/target pixels.")
        raw, identity = [read_rgb(raw_root / identifier / (kind + ".png"))
                         for kind in ("dhan", "dhan-identity")]
        blended = np.rint((raw.astype(np.float32) + source) / 2).astype(np.uint8)
        identity = np.rint((identity.astype(np.float32) + target) / 2).astype(np.uint8)
        rows.append({"id": identifier, "raw_at_50_target": metrics(blended / 255, target / 255),
                     "raw_at_50_identity": metrics(identity / 255, target / 255),
                     "field_at_50_target": row["after"], "field_at_50_identity": row["identity"]})
    return {"strength": .5, "raw_audit_report_sha256": file_hash(raw_root / "report.json"),
            "note": "Raw baseline blended from saved RGB8 PNGs; original raw report used float predictions.",
            "macro_mae_255": {key: float(np.mean([row[key]["mae_255"] for row in rows]))
                              for key in ("raw_at_50_target", "raw_at_50_identity",
                                          "field_at_50_target", "field_at_50_identity")}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("runs/highlight-audit-models"))
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--portraits", type=Path)
    parser.add_argument("--raw-audit", type=Path, help="Completed raw-model audit for a matched-strength comparison")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    run(parser.parse_args())
