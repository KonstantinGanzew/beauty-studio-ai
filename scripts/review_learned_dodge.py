"""Experimental learned face exposure fields applied to original RGB8/16 pixels."""
import argparse
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
import torch
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine, rasterize_features
from beautystudio.imaging import composite, load_rgb, save_rgb, thumbnail
from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb
from training.intrinsic_features import dense_field, features
from training.intrinsic_field_candidate import IntrinsicFieldCandidate
from training.marigold_stable import MarigoldStable


def review(source_path, output, variant='rgb-intrinsic', device='auto', precision='auto', strength=.5):
    if output.exists() or not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('Use a new output directory and strength within 0..1.')
    checksum = digest(source_path)
    source, profile = load_rgb(source_path)
    output.mkdir(parents=True)
    connect = socket.socket.connect
    attempts = []
    faces = skin = intrinsic = decoder = None
    started = time.perf_counter()

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for local learned Dodge & Burn preview.')

    socket.socket.connect = deny_network
    try:
        faces, skin = FaceEngine(), SkinEngine()
        detected = faces.landmarks3d(source)
        if len(detected) != 1 or detected[0].shape != (478, 3) or not np.isfinite(detected[0]).all():
            raise ValueError('The research preview requires exactly one valid face.')
        landmarks = detected[0]
        points = landmarks[:, :2]*[source.shape[1], source.shape[0]]
        low, high = points.min(0), points.max(0)
        axis = (landmarks[454]-landmarks[234])*[source.shape[1], source.shape[0], source.shape[1]]
        yaw = float(np.degrees(np.arctan2(abs(axis[2]), np.linalg.norm(axis[:2]))))
        if min(high-low) < 128 or yaw > 45:
            raise ValueError('Face too small or pose outside the research contract.')
        side, center = max(high-low)*1.35, (low+high)*.5
        left, top = np.maximum(np.floor(center-side*.5), 0).astype(int)
        right, bottom = np.minimum(np.ceil(center+side*.5), [source.shape[1], source.shape[0]]).astype(int)
        if min(right-left, bottom-top) < 128:
            raise ValueError('Detected face crop is too small.')
        area = np.s_[top:bottom, left:right]
        crop = source[area]
        scale = min(1., 384/max(crop.shape[:2]))
        analysis = cv2.resize(crop, (round(crop.shape[1]*scale), round(crop.shape[0]*scale)), interpolation=cv2.INTER_AREA)
        protected = rasterize_features(source.shape[:2], [landmarks[:, :2]], .015).mask > 0
        coarse_protected = cv2.resize(protected[area].astype(np.uint8), (analysis.shape[1], analysis.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        analysis_mask = (skin.predict(analysis, 'face') >= .6) & ~coarse_protected
        noise = []
        intrinsic_info = {'used': False, 'device': None, 'compute_dtype': None, 'fallback': None}
        if variant == 'rgb-intrinsic':
            intrinsic = MarigoldStable(ROOT/'.artifacts/marigold-audit-v1/model', device, precision)
            maps = []
            for seed in (42, 43, 44):
                maps.append(intrinsic.predict(analysis, resolution=384, steps=4, seed=seed))
                noise.append(intrinsic.last_noise.copy())
            components = np.median(np.stack(maps), axis=0).astype(np.float32)
            intrinsic_info = {'used': True, 'device': intrinsic.device,
                              'compute_dtype': str(intrinsic.pipeline.unet.dtype), 'fallback': intrinsic.fallback}
            intrinsic.close()
            intrinsic = None
        else:
            components = np.zeros((3, *analysis.shape), np.float32)
        encoded = features(analysis, components, analysis_mask)
        decoder = IntrinsicFieldCandidate(ROOT/'runs/intrinsic-field-learning-v1', variant, device)
        coarse = decoder.predict(encoded)
        decoder_info = {'device': decoder.device, 'fallback': decoder.fallback,
                        'checkpoint_sha256': decoder.checkpoint_sha256, 'selected_step': decoder.selection_step,
                        'validation_gate_passed': decoder.validation_passed, 'plan_sha256': decoder.plan_sha256,
                        'training_report_sha256': decoder.training_report_sha256}
        decoder.close()
        decoder = None
        fields = dense_field(coarse, crop.shape[:2])
        editable = cv2.resize(analysis_mask.astype(np.uint8), (right-left, bottom-top), interpolation=cv2.INTER_NEAREST) > 0
        editable &= ~protected[area]
        fields[~editable] = 0
        effect = source.copy()
        effect[area] = render_rgb(crop, fields, 'dodge_burn', editable, protected[area])
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[area] = editable.astype(np.uint8)*255
        result = composite(source, effect, mask, strength)
        outside = protected_error = changed = 0
        for y in range(0, source.shape[0], 256):
            band = np.s_[y:y+256]
            delta = np.abs(result[band].astype(np.int32)-source[band].astype(np.int32))
            outside = max(outside, int(delta[mask[band] == 0].max(initial=0)))
            protected_error = max(protected_error, int(delta[protected[band]].max(initial=0)))
            changed += int(np.any(delta != 0, axis=-1).sum())
        for name, pixels in (('source', source), ('effect', effect), ('result', result), ('analysis-source', analysis)):
            save_rgb(output/(name+'.png'), pixels, profile)
        thumbnail(source, output/'source-preview.png', profile)
        thumbnail(result, output/'result-preview.png', profile)
        for name, pixels in (('mask', mask), ('protected', protected.astype(np.uint8)*255),
                             ('analysis-mask', analysis_mask.astype(np.uint8)*255)):
            Image.fromarray(pixels).save(output/(name+'.png'))
        for name, value in (('decoder-field', coarse), ('roi-fields', fields),
                            ('analysis-features', encoded), ('analysis-components', components),
                            ('face-landmarks', landmarks)):
            np.save(output/(name+'.npy'), value, allow_pickle=False)
        report = {'protocol': 'learned-dodge-native-preview-v1', 'variant': variant,
                  'requested_device': device, 'requested_precision': precision,
                  'source_sha256': checksum, 'source_unchanged': digest(source_path) == checksum,
                  'original_shape_hwc': source.shape, 'dtype': str(source.dtype),
                  'roi_xyxy': [int(value) for value in (left, top, right, bottom)], 'analysis_shape_hwc': analysis.shape,
                  'approximate_yaw_degrees': yaw, 'strength': strength, 'intrinsic': intrinsic_info,
                  'noise': noise, 'decoder': decoder_info, 'outside_max_error': outside,
                  'protected_max_error': protected_error, 'changed_pixels': changed,
                  'network_attempts': attempts, 'seconds_including_load_and_save': time.perf_counter()-started,
                  'torch_cpu_threads': torch.get_num_threads(),
                  'base_model_manifest_sha256': digest(ROOT/'models/manifest.json'),
                  'effect_contains_full_strength': True, 'result_strength_applied_once': True,
                  'files_sha256': {path.name: digest(path) for path in output.iterdir() if path.is_file()},
                  'code_sha256': {name: digest(ROOT/name) for name in (
                      'scripts/review_learned_dodge.py', 'training/intrinsic_features.py',
                      'training/intrinsic_field_candidate.py', 'training/intrinsic_field_net.py',
                      'training/marigold_stable.py', 'training/marigold_reference.py',
                      'beautystudio/photometric.py', 'beautystudio/imaging.py',
                      'beautystudio/faces.py', 'beautystudio/engines.py')},
                  'professional_quality_verified': False, 'production_enabled': False,
                  'scope': 'One face only. Synthetic training and validation do not establish professional retouch quality.'}
        assert report['source_unchanged'] and outside == protected_error == 0 and not attempts
        (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Learned Dodge &amp; Burn preview</title>'
            '<style>body{background:#17191d;color:#eee;font:16px sans-serif;padding:24px}.row{display:flex;gap:12px}'
            'figure{width:50%;margin:0}img{width:100%}a{color:#8ed8eb}</style>'
            '<h1>Learned Dodge &amp; Burn — research preview</h1><p>Variant: '+variant+
            '. Native RGB pixels; one face only. Professional quality is not verified. '
            'Effect is full strength; result includes the selected opacity once.</p>'
            '<div class="row"><figure><a href="source.png"><img src="source-preview.png"></a><figcaption>Source</figcaption></figure>'
            '<figure><a href="result.png"><img src="result-preview.png"></a><figcaption>Result</figcaption></figure></div>'
            '<p><a href="effect.png">Full-strength effect</a> · <a href="mask.png">Mask</a> · '
            '<a href="protected.png">Protected features</a> · <a href="report.json">Report</a> · '
            '<a href="decoder-field.npy">Learned field (EV)</a></p>', encoding='utf-8')
        print(json.dumps({key: report[key] for key in ('variant', 'original_shape_hwc', 'dtype', 'changed_pixels',
            'outside_max_error', 'protected_max_error', 'source_unchanged')}))
    finally:
        for engine in (intrinsic, decoder, skin, faces):
            if engine is not None:
                engine.close()
        socket.socket.connect = connect


if __name__ == '__main__':
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=('rgb-control', 'rgb-intrinsic'), default='rgb-intrinsic')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--precision', choices=('auto', 'float32'), default='auto')
    parser.add_argument('--strength', type=float, default=.5)
    args = parser.parse_args()
    review(args.input.resolve(), args.output.resolve(), args.variant, args.device, args.precision, args.strength)
