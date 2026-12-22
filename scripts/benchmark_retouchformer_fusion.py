"""Evaluate a predeclared fusion on all cached face-scale results without new inference."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.imaging import load_mask, load_rgb, outside_mask_error, save_rgb, thumbnail
from beautystudio.model_store import ROOT, digest
from beautystudio.retouch_fusion import fuse_corrections
from beautystudio.retouch_dominance import dominant_corrections
from scripts.benchmark_retouchformer_face_scale import mean_error
from training.retouch_scale_controls import gradient_error, scaled_spots


def benchmark(args):
    if args.output.exists():
        raise ValueError('Use a new fusion review directory.')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    source_study = ROOT / plan['source_study']
    source_report = json.loads((source_study / 'report.json').read_text(encoding='utf-8'))
    source_plan_path = ROOT / plan.get('source_plan', 'data/examples/retouchformer-face-scale-plan-v1.json')
    source_plan = json.loads(source_plan_path.read_text(encoding='utf-8'))
    if digest(source_plan_path) != source_report['plan_sha256']:
        raise ValueError('Face-scale plan changed.')
    for name, checksum in source_report['source_hashes'].items():
        if digest(ROOT / name) != checksum:
            raise ValueError('Face-scale implementation changed.')
    args.output.mkdir(parents=True)
    rows, sections = [], []
    for sample in source_plan['samples']:
        folder = ROOT / sample['directory']
        for name, checksum in sample['files_sha256'].items():
            if digest(folder / name) != checksum:
                raise ValueError('Frozen face crop changed.')
        target, profile = load_rgb(folder / 'source.png')
        mask = load_mask(folder / 'mask.png', target.shape[:2])
        protected = load_mask(folder / 'protected.png', target.shape[:2])
        skin = mask > 0
        seed = int.from_bytes(hashlib.sha256((sample['id']+str(source_plan['seed'])).encode()).digest()[:4], 'little')
        for control in source_plan['controls']:
            name = sample['id']+'-'+control['variant']+'-'+str(control['radius_scale'])
            directory = args.output / name
            directory.mkdir()
            source, introduced, spots = scaled_spots(target, skin, control['variant'], control['radius_scale'], seed)
            stored_input, _ = load_rgb(source_study / name / 'input.png')
            if not np.array_equal(source, stored_input):
                raise ValueError('Cached artificial input differs from its frozen definition.')
            predictions = []
            for method in ('native-tiles', 'face-context-residual'):
                record = next(row for row in source_report['rows'] if row['method'] == method and row['directory'] == name)
                path = source_study / name / (method+'.png')
                if digest(path) != record['result_sha256']:
                    raise ValueError('Cached neural output changed.')
                values, _ = load_rgb(path)
                predictions.append(values)
            variant = plan.get('variant', 'coarse_replace')
            if variant not in ('coarse_replace', 'dominant_coarse'):
                raise ValueError('Unsupported fusion variant.')
            processor = dominant_corrections if variant == 'dominant_coarse' else fuse_corrections
            result, _, inference = processor(source, *predictions, mask, gate_low=plan['gate']['low_rgb8'], gate_high=plan['gate']['high_rgb8'])
            before, after = mean_error(source, target, introduced), mean_error(result, target, introduced)
            native_row = next(row for row in source_report['rows'] if row['method'] == 'native-tiles' and row['directory'] == name)
            outside = outside_mask_error(result, source, mask)
            protected_error = int(np.abs(result.astype(np.int16)-source.astype(np.int16))[protected > 0].max(initial=0))
            if outside or protected_error:
                raise ValueError('Fusion escaped the permitted mask.')
            save_rgb(directory / 'fusion.png', result, profile)
            for label, values in zip(('input', 'native', 'context', 'fusion'), (source, *predictions, result)):
                thumbnail(values, directory / (label+'-view.png'), profile)
            if spots:
                sheet = Image.new('RGB', (480, len(spots)*116), '#181a20')
                draw = ImageDraw.Draw(sheet)
                for index, spot in enumerate(spots):
                    cx, cy = spot['center_xy']
                    left, top = min(max(cx-48, 0), source.shape[1]-96), min(max(cy-48, 0), source.shape[0]-96)
                    bounds = np.s_[top:top+96, left:left+96]
                    for column, (label, values) in enumerate(zip(('original', 'input', 'native', 'context', 'fusion'), (target, source, *predictions, result))):
                        sheet.paste(Image.fromarray(values[bounds]), (96*column, index*116+20))
                        draw.text((96*column+3, index*116+3), label, fill='white')
                sheet.save(directory / 'spots-native.png')
            row = {'source': sample['id'], 'control': control, 'directory': name,
                   'introduced_mae_before': before, 'introduced_mae_after': after,
                   'introduced_error_reduction': 1-after/before if before else None,
                   'native_introduced_error_reduction': native_row['introduced_error_reduction'],
                   'mean_skin_change': mean_error(result, source, skin),
                   'identity_or_unchanged_skin_mae': mean_error(result, target, skin & ~introduced),
                   'unchanged_gradient_mae': gradient_error(result, target, skin & ~introduced),
                   'outside_max_error': outside, 'protected_max_error': protected_error, 'inference': inference,
                   'files_sha256': {path.name: digest(path) for path in directory.iterdir() if path.is_file()}}
            rows.append(row)
            sections.append(f'<section><h2>{html.escape(name)}</h2><div class="row">'+''.join(
                f'<figure><figcaption>{label}</figcaption><img src="{name}/{label}-view.png" alt="{label}"></figure>'
                for label in ('input', 'native', 'context', 'fusion'))+'</div>'
                +f'<p><a href="{name}/fusion.png">Full fusion result</a></p>'
                +(f'<a href="{name}/spots-native.png"><img class="spots" src="{name}/spots-native.png" alt="Six artificial spots at native scale"></a>' if spots else '')+'</section>')
            print(json.dumps({key: row[key] for key in ('directory', 'introduced_error_reduction', 'native_introduced_error_reduction', 'identity_or_unchanged_skin_mae')}), flush=True)
    corrections = [row for row in rows if row['introduced_error_reduction'] is not None]
    identities = [row for row in rows if row['introduced_error_reduction'] is None]
    gate = source_plan['component_gate']
    stats = {'mean_introduced_error_reduction': float(np.mean([row['introduced_error_reduction'] for row in corrections])),
             'worst_introduced_error_reduction': min(row['introduced_error_reduction'] for row in corrections),
             'mean_identity_change_rgb8': float(np.mean([row['mean_skin_change'] for row in identities])),
             'worst_identity_change_rgb8': max(row['mean_skin_change'] for row in identities),
             'mean_unchanged_skin_error_rgb8': float(np.mean([row['identity_or_unchanged_skin_mae'] for row in corrections])),
             'cases_improved_over_native': sum(row['introduced_error_reduction'] > row['native_introduced_error_reduction'] for row in corrections),
             'by_radius_scale': {str(scale): float(np.mean([row['introduced_error_reduction'] for row in corrections if row['control']['radius_scale'] == scale])) for scale in (1, 3)}}
    passed = (stats['mean_introduced_error_reduction'] >= gate['mean_introduced_error_reduction_min']
              and stats['worst_introduced_error_reduction'] >= gate['each_correction_error_reduction_min']
              and stats['mean_identity_change_rgb8'] <= gate['mean_identity_change_max_rgb8']
              and stats['worst_identity_change_rgb8'] <= gate['worst_identity_change_max_rgb8']
              and stats['mean_unchanged_skin_error_rgb8'] <= gate['mean_unchanged_skin_error_max_rgb8']
              and stats['mean_introduced_error_reduction'] > source_report['checks']['native-tiles']['mean_introduced_error_reduction'])
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(args.plan),
              'source_study_report_sha256': digest(source_study / 'report.json'),
              'rows': rows, 'statistics': stats, 'exploratory_gate_passed': passed,
              'source_hashes': {name: digest(ROOT / name) for name in ('scripts/benchmark_retouchformer_fusion.py', 'beautystudio/retouch_fusion.py', 'beautystudio/retouch_dominance.py')},
              'new_inference_calls': 0, 'training_performed': False, 'production_enabled': False,
              'limitation': plan['phase']+' Amplitude is not confidence; no real-defect or professional targets.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    document = '''<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Exploratory neural scale fusion</title><style>body{background:#17191d;color:#eef;font:16px/1.5 system-ui;margin:24px}.row{display:flex;gap:12px}figure{width:24%;margin:0}img{width:100%}.spots{width:480px;max-width:100%}a{color:#9df}</style>
<h1>Exploratory neural scale fusion</h1><p>Reuses the earlier neural outputs. Artificial controls, not independent validation or professional retouch.</p><p><a href="report.json">Numerical report</a></p>'''
    (args.output / 'index.html').write_text(document+''.join(sections), encoding='utf-8')
    print(json.dumps({'statistics': stats, 'exploratory_gate_passed': passed}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'data/examples/retouchformer-fusion-plan-v1.json')
    parser.add_argument('--output', type=Path, required=True)
    benchmark(parser.parse_args())
