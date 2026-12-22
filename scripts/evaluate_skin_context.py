"""Fixed learned detector, native context and reflected-crop controls; no retouch."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from beautystudio.model_store import ROOT, digest
from training.blemish_candidate import load_detector
from training.data import read_rgb
from training.partial_skin import load
from training.skin_context import VARIANTS, context_window, label_bands
from training.skin_transfer import DecoderTail, frozen_digest, normalized
from training.train_partial_skin import metrics, pilot_gates


def aggregate(rows, name, band):
    records = [row['variants'][name]['metrics'][band] for row in rows]
    counts = {key: sum(record[key] for record in records) for key in
              ('candidate_pixels', 'retained_pixels', 'unknown_pixels', 'true_positive', 'false_positive')}
    counts['candidate_recall'] = counts['true_positive'] / counts['candidate_pixels'] if counts['candidate_pixels'] else None
    counts['retained_false_positive_rate'] = counts['false_positive'] / counts['retained_pixels'] if counts['retained_pixels'] else None
    return counts


def overlay(rgb, selected, color):
    result = rgb.copy()
    result[selected] = np.rint(.55 * rgb[selected] + .45 * np.array(color)).astype(np.uint8)
    return result


def comparison(rgb, labels, probabilities, target):
    draft = overlay(overlay(rgb, labels == 0, [0, 240, 220]), labels == 1, [255, 65, 75])
    panels = [('Original', rgb), ('Draft: candidate / retain', draft)]
    panels.extend((name, overlay(rgb, probabilities[name] >= .5, [255, 65, 75])) for name in VARIANTS)
    canvas = Image.new('RGB', (384 * 4, 420 * 2), '#20252b')
    draw = ImageDraw.Draw(canvas)
    for index, (title, pixels) in enumerate(panels):
        x, y = index % 4 * 384, index // 4 * 420
        draw.text((x + 10, y + 10), title, fill='white')
        canvas.paste(Image.fromarray(pixels), (x, y + 36))
    canvas.save(target)


def evaluate(plan_path, output):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    expected_variants = {name: {'mode': mode, 'halo': halo} for name, (mode, halo) in VARIANTS.items()}
    if plan['protocol'] != 'scin-native-context-v1' or plan['variants'] != expected_variants or plan['threshold'] != .5:
        raise ValueError('Unsupported native context plan.')
    for name, checksum in plan['code_sha256'].items():
        if digest(ROOT / name) != checksum:
            raise ValueError('Frozen source changed: ' + name)
    for name, checksum in ((plan['manifest'], plan['manifest_sha256']), (plan['source_report'], plan['source_report_sha256']),
                          (plan['checkpoint'], plan['checkpoint_sha256'])):
        if digest(ROOT / name) != checksum:
            raise ValueError('Frozen experiment asset changed: ' + name)
    previous = json.loads((ROOT / plan['source_report']).read_text(encoding='utf-8'))
    _, samples = load(ROOT / plan['manifest'], allow_drafts=True)
    if len(samples) != 20 or not torch.cuda.is_available():
        raise ValueError('Expected twenty existing development crops and CUDA; CPU comparison is separate.')
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model = load_detector(ROOT / plan['model_source']).eval()
    state = torch.load(ROOT / plan['checkpoint'], map_location='cpu', weights_only=True)
    assert state['plan_sha256'] == previous['plan_sha256'] and state['selected_step'] == plan['selected_training_step']
    tail = DecoderTail(model)
    tail.load_state_dict(state['tail'], strict=True)
    tail.install(model)
    model = model.cuda().eval().requires_grad_(False)
    before = frozen_digest(model, ())
    rows = []
    baseline_max = 0.
    with torch.inference_mode():
        for row, rgb, labels in samples:
            source_path = ROOT / row['source_image']
            if digest(source_path) != row['source_image_sha256']:
                raise ValueError('Original source photograph changed.')
            full = read_rgb(source_path)
            bands = label_bands(labels)
            record = {'id': row['id'], 'split': row['split'], 'variants': {}}
            probabilities = {}
            for name, (mode, halo) in VARIANTS.items():
                pixels, metadata = context_window(full, row['origin_xy'], mode, halo)
                np.testing.assert_array_equal(pixels[halo:halo + 384, halo:halo + 384], rgb)
                begin = time.monotonic()
                all_scores = model(normalized(pixels, 'cuda')).sigmoid().squeeze().cpu().numpy()
                scores = all_scores[halo:halo + 384, halo:halo + 384].copy()
                seconds = time.monotonic() - begin
                assert scores.dtype == np.float32 and scores.shape == (384, 384) and np.isfinite(scores).all()
                if name == 'crop':
                    old_file = (ROOT / plan['source_report']).parent / (row['id'] + '-selected.npy')
                    assert digest(old_file) == previous['files_sha256'][old_file.name]
                    difference = float(np.max(np.abs(scores - np.load(old_file, allow_pickle=False))))
                    baseline_max = max(baseline_max, difference)
                    if difference > plan['baseline_reproduction_max_probability_difference']:
                        raise ValueError('Baseline did not reproduce; stop before interpreting the new contexts.')
                target = output / (row['id'] + '-' + name + '.npy')
                np.save(target, scores, allow_pickle=False)
                probabilities[name] = scores
                record['variants'][name] = {'geometry': metadata, 'input_pixels_sha256': hashlib.sha256(pixels.tobytes()).hexdigest(),
                                            'seconds': seconds, 'file': target.name, 'file_sha256': digest(target),
                                            'metrics': {band: metrics(scores, marks) for band, marks in bands.items()}}
            if row['split'] == 'validation':
                target = output / (row['id'] + '-comparison.png')
                comparison(rgb, labels, probabilities, target)
                record.update(comparison=target.name, comparison_sha256=digest(target))
            rows.append(record)
            print(json.dumps({'id': row['id'], 'split': row['split'], 'variants_completed': len(VARIANTS)}), flush=True)
    gpu_seconds = time.monotonic() - started
    peak = torch.cuda.max_memory_allocated()
    assert before == frozen_digest(model, ())
    model = model.cpu()
    cpu = []
    with torch.inference_mode():
        for row, _, labels in samples:
            if row['split'] != 'validation':
                continue
            mode, halo = VARIANTS[plan['cpu_check_variant']]
            pixels, _ = context_window(read_rgb(ROOT / row['source_image']), row['origin_xy'], mode, halo)
            begin = time.monotonic()
            scores = model(normalized(pixels, 'cpu')).sigmoid().squeeze().numpy()[halo:halo + 384, halo:halo + 384].copy()
            elapsed = time.monotonic() - begin
            gpu = np.load(output / (row['id'] + '-' + plan['cpu_check_variant'] + '.npy'), allow_pickle=False)
            target = output / (row['id'] + '-cpu.npy')
            np.save(target, scores, allow_pickle=False)
            cpu.append({'id': row['id'], 'variant': plan['cpu_check_variant'], 'seconds': elapsed,
                        'max_probability_difference': float(np.abs(scores - gpu).max()),
                        'threshold_disagreements': int(np.sum((scores >= .5) != (gpu >= .5))),
                        'metrics': metrics(scores, labels), 'file': target.name, 'file_sha256': digest(target)})
    assert before == frozen_digest(model, ())
    aggregates = {split: {name: {band: aggregate([row for row in rows if row['split'] == split], name, band)
                                for band in ('all', 'edge64', 'interior')} for name in VARIANTS}
                  for split in ('train', 'validation')}
    gates = {name: pilot_gates(previous['history'][0]['validation'], aggregates['validation'][name]['all'],
                              [row['variants'][name]['metrics']['all'] for row in rows if row['split'] == 'validation'], plan['gates'])
             for name in VARIANTS}
    result = {'completed': True, 'plan': plan, 'plan_sha256': digest(plan_path), 'rows': rows,
              'aggregates': aggregates, 'pilot_gates': gates, 'cpu': cpu,
              'baseline_max_probability_difference': baseline_max, 'model_before_after_sha256': before,
              'gpu_phase_seconds': gpu_seconds, 'total_seconds': time.monotonic() - started,
              'peak_cuda_allocated_bytes': peak, 'torch': torch.__version__,
              'new_training': False, 'production_enabled': False, 'expert_verified': False, 'independent_test': False,
              'files_sha256': {path.name: digest(path) for path in output.iterdir() if path.is_file()}}
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'completed': True, 'validation': aggregates['validation'], 'gates': gates,
                      'total_seconds': result['total_seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.plan, args.output)
