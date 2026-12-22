"""Local experimental geometry-assisted Portrait Volumes preview, without Photoshop registration."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.imaging import composite, feather_inside, load_rgb, save_rgb, thumbnail
from beautystudio.model_store import digest
from beautystudio.photometric import render_rgb
from beautystudio.volumes import PortraitVolumeEngine
from scripts.validate_photometric_highres import peak_working_set


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--strength', type=float, default=.5)
    args = parser.parse_args()
    if not np.isfinite(args.strength) or not 0 <= args.strength <= 1:
        raise ValueError('Strength must be in [0,1].')
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Use a new empty review directory.')
    checksum = digest(args.input)
    source, profile = load_rgb(args.input)
    faces, skin = FaceEngine(), SkinEngine()
    started = time.perf_counter()
    try:
        prediction = PortraitVolumeEngine(faces, skin).predict(source)
        mask = feather_inside(prediction.mask, 2)
        effect = render_rgb(source, prediction.fields, 'dodge_burn', mask > 0, prediction.protected > 0)
        result = composite(source, effect, mask, args.strength)
        processing = time.perf_counter() - started
        outside = protected = changed = maximum = 0
        for y in range(0, source.shape[0], 128):
            area = np.s_[y:y + 128]
            difference = np.abs(result[area].astype(np.int32) - source[area].astype(np.int32))
            outside = max(outside, int(difference[mask[area] == 0].max(initial=0)))
            protected = max(protected, int(difference[prediction.protected[area] > 0].max(initial=0)))
            changed += int(np.any(difference > 0, axis=-1).sum())
            maximum = max(maximum, int(difference.max(initial=0)))
        assert outside == protected == 0 and digest(args.input) == checksum
        args.output.mkdir(parents=True, exist_ok=True)
        for name, pixels in (('source', source), ('result', result)):
            save_rgb(args.output / (name + '.png'), pixels, profile)
            thumbnail(pixels, args.output / (name + '-preview.png'), profile)
        Image.fromarray(mask).save(args.output / 'mask.png')
        Image.fromarray(prediction.protected).save(args.output / 'protected.png')
        np.savez_compressed(args.output / 'fields.npz', fields=prediction.fields)
        report = {**prediction.report, 'production_enabled': False, 'reference_available': False,
                  'source_sha256': checksum, 'source_unchanged': True, 'width': source.shape[1], 'height': source.shape[0],
                  'bit_depth': source.dtype.itemsize * 8, 'strength': args.strength, 'changed_pixels': changed,
                  'maximum_rgb_change': maximum, 'outside_max_rgb_error': outside, 'protected_max_rgb_error': protected,
                  'protected_pixels': int((prediction.protected > 0).sum()), 'mask_pixels': int((mask > 0).sum()),
                  'processing_seconds_excluding_load_save': processing, 'peak_working_set_bytes': peak_working_set()}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Portrait Volumes · эксперимент</title><style>
body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:30px}main{max-width:1400px;margin:auto}
.images{display:flex;gap:12px}.images figure{width:50%;margin:0}img{width:100%;height:auto}a{color:#8ed8eb}
</style><main><h1>Portrait Volumes · эксперимент</h1>
<p>Нейросетевая геометрия лица и ограниченное усиление оценённого светотеневого рисунка.
Фотография не размывается; черты лица не перемещаются. Эталона нет, профессиональное качество не подтверждено.
Макияж, пигментация и тени могут влиять на оценку света. Проверьте результат в исходном разрешении.</p>
<div class="images"><figure><figcaption>Исходник</figcaption><a href="source.png"><img src="source-preview.png" alt="Исходник"></a></figure>
<figure><figcaption>Кандидат</figcaption><a href="result.png"><img src="result-preview.png" alt="Кандидат"></a></figure></div>
<p><a href="mask.png">Маска</a> · <a href="protected.png">Защита</a> · <a href="fields.npz">Карта экспозиции</a> ·
<a href="report.json">Измерения и ограничения</a></p></main>''', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('accepted_faces', 'width', 'height', 'bit_depth',
                        'changed_pixels', 'outside_max_rgb_error', 'protected_max_rgb_error', 'processing_seconds_excluding_load_save')}))
    finally:
        skin.close()
        faces.close()


if __name__ == '__main__':
    main()
