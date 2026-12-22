"""Apply an unvalidated Mattifier candidate locally for visual review, never in Photoshop."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.imaging import as_rgb8, composite, feather_inside, load_rgb, save_rgb, thumbnail
from beautystudio.model_store import digest
from beautystudio.photometric import render_rgb
from scripts.validate_photometric_highres import peak_working_set
from training.field_inference import FieldCandidate, predict_fields
from training.highlight_fields import DhanFieldCandidate, bound_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--candidate", choices=["field", "dhan"], default="field")
    parser.add_argument("--strength", type=float, default=.5)
    args = parser.parse_args()
    if not np.isfinite(args.strength) or not 0 <= args.strength <= 1:
        raise ValueError("Strength must be in [0,1].")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Review output must be new or empty.")
    candidate = (DhanFieldCandidate if args.candidate == "dhan" else FieldCandidate)(args.model_dir, args.device)
    if candidate.module != "mattifier":
        raise ValueError("Expected a Mattifier research candidate.")
    source_digest = digest(args.input)
    source, profile = load_rgb(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    skin, face = SkinEngine(), FaceEngine()
    try:
        print("Estimating skin and protected facial regions...", flush=True)
        probability = skin.predict(source)
        protection = face.protect(source)
        protected = protection.mask > 0
        editable = (probability >= .55) & ~protected
        del probability
        if not editable.any():
            raise ValueError("No editable skin found; no correction produced.")
        mask = feather_inside(editable.astype(np.uint8) * 255, 2)
        print("Predicting specular fields at native spatial resolution...", flush=True)
        fields = predict_fields(candidate.predict, as_rgb8(source), editable, candidate.tile,
                                candidate.module, candidate.limit)
        if args.candidate == "dhan":
            bound_fields(source, fields)
        effect = render_rgb(source, fields, "mattifier", editable, protected)
        result = composite(source, effect, mask, args.strength)
        elapsed = time.perf_counter() - started
        outside_error = protected_error = brightening = changed = 0
        saturated_error = 0
        maximum = np.iinfo(source.dtype).max
        for y in range(0, source.shape[0], 256):
            area = np.s_[y:y+256]
            difference = result[area].astype(np.int32) - source[area].astype(np.int32)
            absolute = np.abs(difference)
            outside_error = max(outside_error, int(absolute[mask[area] == 0].max(initial=0)))
            protected_error = max(protected_error, int(absolute[protected[area]].max(initial=0)))
            saturated = source[area].max(axis=-1) / maximum >= .98
            saturated_error = max(saturated_error, int(absolute[saturated].max(initial=0)))
            brightening = max(brightening, int(difference.max(initial=0)))
            changed += int((absolute.max(axis=-1) > 0).sum())
        assert outside_error == protected_error == saturated_error == brightening == 0
        for name, pixels in (("source", source), ("result", result)):
            save_rgb(args.output / f"{name}.png", pixels, profile)
            thumbnail(pixels, args.output / f"{name}-preview.png", profile)
        Image.fromarray(mask).save(args.output / "mask.png")
        Image.fromarray(protection.mask).save(args.output / "protected.png")
        # Lossless fields allow independent rendering/review of this candidate.
        np.savez_compressed(args.output / "fields.npz", fields=fields)
        source_unchanged = digest(args.input) == source_digest
        assert source_unchanged
        report = {"module": "mattifier", "candidate": args.candidate,
                  "production_enabled": False, "professional_quality_evaluated": False,
                  "reference_available": False, "source_sha256": source_digest,
                  "source_unchanged": source_unchanged, "model_sha256": candidate.card["sha256"],
                  "width": source.shape[1], "height": source.shape[0], "bit_depth": source.dtype.itemsize * 8,
                  "strength": args.strength, "skin_threshold": .55, "faces": protection.accepted,
                  "face_search_limited": protection.search_limited, "changed_pixels": changed,
                  "protected_pixels": int(protected.sum()), "outside_max_rgb_error": outside_error,
                  "protected_max_rgb_error": protected_error, "saturated_max_rgb_error": saturated_error,
                  "max_rgb_brightening": brightening, "field_max": float(fields.max()),
                  "providers": (candidate.providers if args.candidate == "dhan" else candidate.session.get_providers()),
                  "fallback": candidate.fallback,
                  "field_adapter": candidate.card if args.candidate == "dhan" else None,
                  "processing_seconds_excluding_load_save": elapsed, "peak_working_set_bytes": peak_working_set(),
                  "limitations": [
                      ("Pretrained DHAN-SHR with experimental field adapter; not trained or validated for Beauty skin."
                       if args.candidate == "dhan" else "Synthetic training only; false correction of lighting or pigment is possible."),
                                  "Face protection uses landmarks; it does not identify every mole or freckle.",
                                  "Numerical invariants do not establish preservation of pores or correct highlight detection."]}
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (args.output / "index.html").write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Mattifier — исследовательский просмотр</title><style>
body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}main{max-width:1400px;margin:auto}
.images{display:flex;gap:12px}.images figure{width:50%;margin:0}img{width:100%;height:auto}a{color:#8ed8eb}
</style><main><h1>Mattifier · проверка кандидата</h1>
<p>Исследовательский кандидат; сведения о модели и способе коррекции находятся в отчёте. Эталона для этого снимка нет.
Это исследовательский результат, качество ретуши не подтверждено; модуль в Photoshop недоступен.</p>
<div class="images"><figure><figcaption>Исходник</figcaption><a href="source.png"><img src="source-preview.png" alt="Исходник"></a></figure>
<figure><figcaption>Кандидат</figcaption><a href="result.png"><img src="result-preview.png" alt="Результат кандидата"></a></figure></div>
<p><a href="mask.png">Маска</a> · <a href="protected.png">Защита</a> · <a href="report.json">Измерения</a> ·
<a href="fields.npz">Карты блика</a></p><p>Откройте изображения для проверки текстуры в исходном разрешении.</p></main>''', encoding="utf-8")
        print(json.dumps(report))
    finally:
        skin.close()
        face.close()
        if args.candidate == "dhan":
            candidate.close()


if __name__ == "__main__":
    main()
