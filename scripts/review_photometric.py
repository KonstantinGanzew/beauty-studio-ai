"""Local face-context review of unvalidated Skin Tone / Dodge & Burn fields, RGB8/16."""
import argparse
import html
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.imaging import feather_inside, load_rgb, save_rgb, thumbnail
from beautystudio.model_store import digest
from beautystudio.photometric import render_rgb
from scripts.validate_photometric_highres import peak_working_set
from training.face_fields import predict_face_fields
from training.field_inference import FieldCandidate
from training.license_assets import copy_license_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    parser.add_argument('--strength', type=float, default=.5)
    args = parser.parse_args()
    if not np.isfinite(args.strength) or not 0 <= args.strength <= 1:
        raise ValueError('Strength must be in [0,1].')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Review output must be new or empty.')
    run_started = time.perf_counter()
    candidate = FieldCandidate(args.model_dir, args.device)
    if candidate.module not in ('skin_tone', 'dodge_burn'):
        raise ValueError('Expected a Skin Tone or Dodge & Burn candidate.')
    checksum = digest(args.input)
    source, profile = load_rgb(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    skin, face = SkinEngine(), FaceEngine()
    started = time.perf_counter()
    load_seconds = started - run_started
    try:
        print('Estimating skin, face context and protected features...', flush=True)
        probability = skin.predict(source)
        protection = face.protect(source)
        protected = protection.mask > 0
        editable = (probability >= .55) & ~protected
        del probability
        print('Predicting whole-face fields; original pixels keep their native resolution...', flush=True)
        fields, support, analysis = predict_face_fields(candidate, source, editable, protected, protection.regions)
        mask = feather_inside(support.astype(np.uint8) * 255, 2)
        # Strength and feather act on the correction field, not by filtering the photograph.
        for y in range(0, source.shape[0], 128):
            fields[y:y + 128] *= (mask[y:y + 128, ..., None].astype(np.float32) / 255) * args.strength
        result = render_rgb(source, fields, candidate.module, support, protected)
        seconds = time.perf_counter() - started
        outside = protected_error = changed = maximum = 0
        for y in range(0, source.shape[0], 128):
            area = np.s_[y:y + 128]
            difference = np.abs(result[area].astype(np.int32) - source[area].astype(np.int32))
            outside = max(outside, int(difference[mask[area] == 0].max(initial=0)))
            protected_error = max(protected_error, int(difference[protected[area]].max(initial=0)))
            changed += int(np.any(difference > 0, axis=-1).sum())
            maximum = max(maximum, int(difference.max(initial=0)))
        assert outside == protected_error == 0 and digest(args.input) == checksum
        save_started = time.perf_counter()
        for name, pixels in (('source', source), ('result', result)):
            save_rgb(args.output / (name + '.png'), pixels, profile)
            thumbnail(pixels, args.output / (name + '-preview.png'), profile)
        Image.fromarray(mask).save(args.output / 'mask.png')
        Image.fromarray(protection.mask).save(args.output / 'protected.png')
        np.savez_compressed(args.output / 'fields.npz', fields=fields)
        copy_license_assets(candidate.card['data_audit']['dataset'], args.model_dir, args.output)
        if candidate.card.get('pretrained'):
            for name in ('Apache-2.0.txt', 'upstream-model-card.md'):
                shutil.copyfile(args.model_dir / name, args.output / name)
        shutil.copyfile(args.model_dir / 'model-card.json', args.output / 'model-card.json')
        report = {'module': candidate.module, 'model_sha256': candidate.card['sha256'],
                  'production_enabled': False, 'professional_quality_evaluated': False, 'reference_available': False,
                  'source_sha256': checksum, 'source_unchanged': True, 'width': source.shape[1], 'height': source.shape[0],
                  'bit_depth': source.dtype.itemsize * 8, 'strength': args.strength,
                  'field_scaling': 'strength times feather mask before native-pixel rendering',
                  'face_analysis': analysis, 'protected_pixels': int(protected.sum()), 'masked_pixels': int((mask > 0).sum()),
                  'changed_pixels': changed, 'maximum_rgb_change': maximum, 'outside_max_rgb_error': outside,
                  'protected_max_rgb_error': protected_error, 'providers': candidate.session.get_providers(),
                  'fallback': candidate.fallback, 'processing_seconds_excluding_load_save': seconds,
                  'load_seconds': load_seconds, 'artifact_save_seconds': time.perf_counter() - save_started,
                  'elapsed_seconds_through_artifact_save': time.perf_counter() - run_started,
                  'peak_working_set_bytes': peak_working_set(),
                  'limitations': ['Synthetic training references are not professional retouch labels.',
                                  'Face-only context; body consistency and professional quality are not established.',
                                  'Masks/landmarks can be wrong; freckles, makeup and intended shadows may be affected.']}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        title = html.escape({'skin_tone': 'Skin Tone', 'dodge_burn': 'Dodge & Burn'}[candidate.module])
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>''' + title + ''' — исследовательский просмотр</title><style>
body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}main{max-width:1400px;margin:auto}
.images{display:flex;gap:12px}.images figure{width:50%;margin:0}img{width:100%;height:auto}a{color:#8ed8eb}
</style><main><h1>''' + title + ''' · контекст лица</h1>
<p>Исследовательский кандидат, эталона для этого снимка нет. Качество ретуши не подтверждено; модуль в Photoshop недоступен.
Модель анализирует уменьшенную область лица, а карта коррекции применяется к исходным пикселям.</p>
<div class="images"><figure><figcaption>Исходник</figcaption><a href="source.png"><img src="source-preview.png" alt="Исходник"></a></figure>
<figure><figcaption>Кандидат</figcaption><a href="result.png"><img src="result-preview.png" alt="Кандидат"></a></figure></div>
<p><a href="mask.png">Маска</a> · <a href="protected.png">Защита</a> · <a href="report.json">Измерения</a> ·
<a href="fields.npz">Карты коррекции</a> · <a href="model-card.json">Карточка модели и происхождение</a></p>
<p>Откройте изображения для проверки текстуры в исходном разрешении.</p></main>''', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('module', 'width', 'height', 'bit_depth', 'changed_pixels',
                        'outside_max_rgb_error', 'protected_max_rgb_error', 'processing_seconds_excluding_load_save')}))
    finally:
        skin.close()
        face.close()
        candidate.session = None


if __name__ == '__main__':
    main()
