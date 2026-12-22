"""Local face-only intrinsic Dodge & Burn preview; not registered as a Photoshop module."""
import argparse
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine, rasterize_features
from beautystudio.imaging import composite, load_rgb, save_rgb, thumbnail
from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb
from training.intrinsic_dodge import predict
from training.marigold_stable import MarigoldStable


def review(source_path, output, device, precision, method, strength):
    if output.exists() or not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Use a new output directory and strength within 0..1.')
    checksum = digest(source_path)
    source, profile = load_rgb(source_path)
    output.mkdir(parents=True)
    connect = socket.socket.connect
    attempts = []
    faces = skin = model = None

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for local intrinsic retouch preview.')

    socket.socket.connect = deny_network
    started = time.perf_counter()
    try:
        faces, skin = FaceEngine(), SkinEngine()
        detected = faces.landmarks3d(source)
        if len(detected) != 1 or not np.isfinite(detected[0]).all():
            raise ValueError('This research preview requires exactly one detected face.')
        points = detected[0][:, :2] * [source.shape[1], source.shape[0]]
        low, high = points.min(0), points.max(0)
        side = max(high-low) * 1.35
        center = (low+high)*.5
        left, top = np.maximum(np.floor(center-side*.5), 0).astype(int)
        right, bottom = np.minimum(np.ceil(center+side*.5), [source.shape[1], source.shape[0]]).astype(int)
        if min(right-left, bottom-top) < 128:
            raise ValueError('Detected face crop is too small.')
        area = np.s_[top:bottom, left:right]
        crop = source[area]
        factor = min(1., 768/max(crop.shape[:2]))
        analysis = cv2.resize(crop, (round(crop.shape[1]*factor), round(crop.shape[0]*factor)), interpolation=cv2.INTER_AREA)
        model = MarigoldStable(ROOT / '.artifacts/marigold-audit-v1/model', device, precision)
        predictions, noise = [], []
        for seed in (42, 43, 44):
            predictions.append(model.predict(analysis, resolution=768, steps=4, seed=seed))
            noise.append(model.last_noise.copy())
        components = np.median(np.stack(predictions), axis=0).astype(np.float32)
        device_used, fallback, dtype = model.device, model.fallback, str(model.pipeline.unet.dtype)
        model.close()
        model = None
        skin_mask = skin.predict(analysis, 'face') >= .6
        _, coarse, valid, _, fit = predict(analysis, components, skin_mask, faces, method, strength=1.)
        protected = rasterize_features(source.shape[:2], [detected[0][:, :2]], .015).mask > 0
        fields = cv2.resize(coarse[..., 0], (right-left, bottom-top), interpolation=cv2.INTER_LINEAR)[..., None]
        editable = cv2.resize(valid.astype(np.uint8), (right-left, bottom-top), interpolation=cv2.INTER_NEAREST) > 0
        editable &= ~protected[area]
        fields[~editable] = 0
        effect = source.copy()
        effect[area] = render_rgb(crop, fields, 'dodge_burn', editable, protected[area])
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[area] = editable.astype(np.uint8)*255
        result = composite(source, effect, mask, strength)
        maximum_outside = maximum_protected = changed = 0
        for y in range(0, source.shape[0], 256):
            band = np.s_[y:y+256]
            delta = np.abs(result[band].astype(np.int32)-source[band].astype(np.int32))
            maximum_outside = max(maximum_outside, int(delta[mask[band] == 0].max(initial=0)))
            maximum_protected = max(maximum_protected, int(delta[protected[band]].max(initial=0)))
            changed += int(np.any(delta != 0, axis=-1).sum())
        for name, pixels in (('source', source), ('effect', effect), ('result', result)):
            save_rgb(output / (name+'.png'), pixels, profile)
        thumbnail(source, output / 'source-preview.png', profile)
        thumbnail(result, output / 'result-preview.png', profile)
        Image.fromarray(mask).save(output / 'mask.png')
        Image.fromarray(protected.astype(np.uint8)*255).save(output / 'protected.png')
        np.save(output / 'roi-fields.npy', fields, allow_pickle=False)
        np.save(output / 'analysis-components.npy', components, allow_pickle=False)
        report = {'protocol': 'intrinsic-dodge-native-preview-v1', 'source_sha256': checksum,
                  'source_unchanged': digest(source_path) == checksum,
                  'original_shape_hwc': source.shape, 'dtype': str(source.dtype),
                  'roi_xyxy': [int(v) for v in (left, top, right, bottom)], 'analysis_shape_hwc': analysis.shape,
                  'device': device_used, 'compute_dtype': dtype, 'fallback': fallback, 'noise': noise,
                  'method': method, 'strength': strength, 'fit': fit,
                  'outside_max_error': maximum_outside, 'protected_max_error': maximum_protected,
                  'changed_pixels': changed, 'network_attempts': attempts,
                  'seconds_including_load_and_save': time.perf_counter()-started,
                  'effect_contains_full_strength': True, 'result_strength_applied_once': True,
                  'files_sha256': {name: digest(output/name) for name in (
                      'source.png', 'effect.png', 'result.png', 'mask.png', 'protected.png',
                      'roi-fields.npy', 'analysis-components.npy')},
                  'code_sha256': {name: digest(ROOT/name) for name in (
                      'training/intrinsic_dodge.py', 'training/marigold_stable.py',
                      'scripts/review_intrinsic_dodge.py')},
                  'professional_quality_verified': False, 'production_enabled': False,
                  'scope': 'One face only. Existing synthetic correction gates failed. Research preview.'}
        assert report['source_unchanged'] and maximum_outside == maximum_protected == 0
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Intrinsic Dodge preview</title>'
            '<style>body{background:#17191d;color:#eee;font:16px sans-serif;padding:24px}.row{display:flex;gap:12px}'
            'figure{width:50%;margin:0}img{width:100%}a{color:#8ed8eb}</style>'
            '<h1>Intrinsic Dodge &amp; Burn — experimental preview</h1>'
            '<p>One face, native pixels. The correction candidate has not passed the synthetic quality gates. '
            'Source file is unchanged. Effect is full strength; result includes the selected opacity once.</p>'
            '<div class="row"><figure><a href="source.png"><img src="source-preview.png"></a><figcaption>Source</figcaption></figure>'
            '<figure><a href="result.png"><img src="result-preview.png"></a><figcaption>Result</figcaption></figure></div>'
            '<p><a href="effect.png">Full-strength effect</a> · <a href="mask.png">Mask</a> · '
            '<a href="protected.png">Protected features</a> · <a href="report.json">Report</a></p>', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('original_shape_hwc', 'dtype', 'roi_xyxy', 'device',
            'changed_pixels', 'outside_max_error', 'protected_max_error', 'source_unchanged')}))
    finally:
        for engine in (model, skin, faces):
            if engine is not None:
                engine.close()
        socket.socket.connect = connect


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--precision', choices=('auto', 'float32'), default='auto')
    parser.add_argument('--method', choices=('fixed', 'adaptive'), default='adaptive')
    parser.add_argument('--strength', type=float, default=.5)
    args = parser.parse_args()
    review(args.input.resolve(), args.output.resolve(), args.device, args.precision, args.method, args.strength)
