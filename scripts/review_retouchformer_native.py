"""Review a full-resolution reference retouch locally, retaining RGB8/16 and masks."""
import argparse
import html
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.imaging import as_rgb8, composite, load_mask, load_rgb, outside_mask_error, sample_max, save_rgb, thumbnail
from beautystudio.model_store import ROOT, digest
from beautystudio.retouch_tiling import native_retouch
from training.retouchformer_reference import CATALOG


def review(args):
    import torch
    from training.retouchformer_native import RetouchFormerNative
    from beautystudio.engines import SkinEngine
    from beautystudio.faces import FaceEngine

    if args.output.exists():
        raise ValueError('Use a new review directory.')
    source_hash = digest(args.input)
    source, profile = load_rgb(args.input)
    maximum = sample_max(source)
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    started = time.perf_counter()
    attempts, connection = [], socket.socket.connect

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network calls are disabled during local model loading and retouching.')

    socket.socket.connect = deny_network
    model = None
    try:
        faces = FaceEngine()
        try:
            protection = faces.protect(source)
            protected = protection.mask
            face_report = {'detected': protection.detected, 'accepted': protection.accepted,
                           'search_limited': protection.search_limited, 'at_capacity': protection.at_capacity}
        finally:
            faces.close()
        if args.mask:
            mask = load_mask(args.mask, source.shape[:2])
            mask_origin = {'kind': 'supplied', 'sha256': digest(args.mask)}
        else:
            skin = SkinEngine()
            try:
                mask = (skin.predict(source, args.region) >= .6).astype(np.uint8)*255
            finally:
                skin.close()
            mask_origin = {'kind': 'MediaPipe selfie multiclass', 'region': args.region, 'threshold': .6}
        mask[protected > 0] = 0
        model = RetouchFormerNative(args.model_dir, args.device)
        compute_start = time.perf_counter()

        def progress(fraction, message):
            print(json.dumps({'progress': fraction, 'message': message}), flush=True)

        result, effect, inference = native_retouch(model, source, mask, args.strength, progress=progress)
        compute_seconds = time.perf_counter()-compute_start
        inference.update({'device': model.device, 'fallback': model.fallback,
                           'model_sha256': next(row['sha256'] for row in model.reference.catalog['assets'] if row['path'] == 'gen_best.pth')})
    finally:
        if model:
            model.close()
        socket.socket.connect = connection
    outside = outside_mask_error(result, source, mask)
    protected_error, changed, error_sum, max_change = 0, 0, 0., 0
    for top in range(0, source.shape[0], 256):
        error = np.abs(result[top:top+256].astype(np.int32)-source[top:top+256].astype(np.int32))
        support = mask[top:top+256] > 0
        protected_band = protected[top:top+256] > 0
        if protected_band.any():
            protected_error = max(protected_error, int(error[protected_band].max()))
        changed += int(np.any(error > 0, axis=2).sum())
        if support.any():
            error_sum += float(error[support].astype(np.float64).sum())
            max_change = max(max_change, int(error[support].max()))
    if outside != 0 or protected_error != 0:
        raise ValueError('Retouch escaped the permitted support.')
    save_rgb(args.output / 'result.png', result, profile)
    save_rgb(args.output / 'effect.png', effect, profile)
    Image.fromarray(mask).save(args.output / 'mask.png')
    Image.fromarray(protected).save(args.output / 'protected.png')
    thumbnail(source, args.output / 'source-view.png', profile)
    thumbnail(result, args.output / 'result-view.png', profile)
    displayed_source, displayed_result = as_rgb8(source), as_rgb8(result)
    displayed_difference = np.empty_like(displayed_source)
    for top in range(0, source.shape[0], 256):
        difference = np.abs(displayed_result[top:top+256].astype(np.int16)-displayed_source[top:top+256].astype(np.int16))
        displayed_difference[top:top+256] = np.clip(difference*8, 0, 255).astype(np.uint8)
    thumbnail(displayed_difference, args.output / 'difference-x8-view.png')
    crops = []
    for index, (left, top) in enumerate(args.crop):
        if not (0 <= left <= source.shape[1]-512 and 0 <= top <= source.shape[0]-512):
            raise ValueError('Native review crop must fit the source without resizing.')
        bounds = np.s_[top:top+512, left:left+512]
        sheet = Image.new('RGB', (1536, 540), '#181a20')
        draw = ImageDraw.Draw(sheet)
        for column, (label, values) in enumerate((('original', displayed_source), ('result', displayed_result), ('difference x8', displayed_difference))):
            sheet.paste(Image.fromarray(values[bounds]), (512*column, 28))
            draw.text((512*column+6, 7), label, fill='white')
        name = f'native-crop-{index+1}.png'
        sheet.save(args.output / name)
        crops.append({'filename': name, 'origin_xy': [left, top], 'size': 512, 'resized': False})
    del displayed_source, displayed_result, displayed_difference
    loaded_result, result_profile = load_rgb(args.output / 'result.png')
    loaded_effect, effect_profile = load_rgb(args.output / 'effect.png')
    if (loaded_result.dtype != source.dtype or loaded_effect.dtype != source.dtype
            or result_profile != profile or effect_profile != profile
            or not np.array_equal(loaded_result, result)
            or not np.array_equal(composite(source, loaded_effect, load_mask(args.output / 'mask.png', mask.shape), args.strength), result)):
        raise ValueError('Saved RGB/profile/mask reconstruction differs from the computed result.')
    if digest(args.input) != source_hash:
        raise ValueError('Source file changed during processing.')
    files = ('result.png', 'effect.png', 'mask.png', 'protected.png', 'source-view.png', 'result-view.png', 'difference-x8-view.png')
    report = {'protocol': 'retouchformer-native-image-v1', 'source_sha256': source_hash, 'source_unchanged': True,
              'shape': list(source.shape), 'dtype': str(source.dtype), 'profile_preserved': True,
              'mask_origin': mask_origin, 'face_protection': face_report, 'inference': inference,
              'outside_mask_max_error': outside, 'protected_max_error': protected_error,
              'changed_pixels': changed, 'mean_support_rgb8_change': error_sum/max(1, inference['support_pixels']*3)*255/maximum,
              'max_support_rgb8_change': max_change*255/maximum,
              'saved_effect_mask_reconstruction_exact': True, 'crops': crops, 'network_attempts': attempts,
              'files_sha256': {name: digest(args.output / name) for name in (*files, *(row['filename'] for row in crops))},
              'catalog_sha256': digest(CATALOG), 'compute_seconds': compute_seconds, 'seconds': time.perf_counter()-started,
              'source_hashes': {name: digest(ROOT / name) for name in ('scripts/review_retouchformer_native.py',
                               'training/retouchformer_native.py', 'training/retouchformer_reference.py', 'beautystudio/retouch_tiling.py')},
              'training_performed': False, 'professional_quality_verified': False, 'production_enabled': False,
              'limitation': 'Full-resolution engineering review of a face-trained model; original unretouched pixels are not professional targets. Body quality is unverified.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    document = '''<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>RetouchFormer · full-resolution local review</title><style>body{background:#17191d;color:#eef;font:16px/1.5 system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}img{width:100%}a{color:#9df}.crop{display:block;width:auto;max-width:100%;margin:12px 0}</style>
<h1>RetouchFormer · full-resolution local review</h1><p>Overlapping neural patches at native scale. Experimental output, not approved professional retouch. Facial features are protected by a separate mask.</p><main>'''
    for name in ('source-view', 'result-view', 'difference-x8-view'):
        document += f'<figure><figcaption>{name}</figcaption><img src="{name}.png" alt="{name}"></figure>'
    document += '</main><p><a href="report.json">Metrics</a> · <a href="result.png">Full result</a> · <a href="effect.png">Unmasked effect</a> · <a href="mask.png">Mask</a></p>'
    for crop in crops:
        name = html.escape(crop['filename'])
        document += f'<a href="{name}"><img class="crop" src="{name}" alt="Native 512-pixel comparison"></a>'
    (args.output / 'index.html').write_text(document, encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('shape', 'dtype', 'changed_pixels', 'mean_support_rgb8_change', 'inference', 'compute_seconds', 'seconds')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--mask', type=Path)
    parser.add_argument('--region', choices=('face', 'body', 'both'), default='both')
    parser.add_argument('--strength', type=float, default=1.)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--crop', nargs=2, type=int, action='append', default=[])
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    for path in args.dependency_dir:
        sys.path.insert(0, str(path.resolve()))
    review(args)
