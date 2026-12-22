"""Run fixed native body diagnostics on DirectML and CPU, keeping all results."""
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from beautystudio.model_store import ROOT, digest
from training.body_photometric_candidate import BodyPhotometricCandidate
from training.pixelmaster_candidate import compose


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def measurements(source, target, result, raw, editable):
    delta = np.abs(result.astype(np.int32) - source.astype(np.int32))
    interior = cv2.erode(editable.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    gradient = []
    for image in (target, result):
        value = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
        gradient.append(cv2.Sobel(value, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(value, cv2.CV_32F, 0, 1) ** 2)
    raw8 = np.rint(np.clip(raw, 0, 1) * 255).astype(np.int32)
    return {'before_mae_rgb8': float(np.abs(source.astype(np.int32) - target)[editable].mean()),
            'after_mae_rgb8': float(np.abs(result.astype(np.int32) - target)[editable].mean()),
            'editable_mean_change_rgb8': float(delta[editable].mean()),
            'editable_max_change_rgb8': int(delta[editable].max()),
            'outside_max_change_rgb8': int(delta[~editable].max(initial=0)),
            'raw_outside_max_change_rgb8': int(np.abs(raw8 - source)[~editable].max(initial=0)),
            'gradient_energy_ratio_to_target': float(gradient[1][interior].mean() / max(float(gradient[0][interior].mean()), 1e-10))}


def summarize(rows, limits):
    changed = [row for row in rows if row['variant'] != 'identity']
    unchanged = [row for row in rows if row['variant'] == 'identity']
    result = {'correction_count': len(changed), 'identity_count': len(unchanged),
              'correction_before_rgb8': float(np.mean([row['before_mae_rgb8'] for row in changed])),
              'correction_after_rgb8': float(np.mean([row['after_mae_rgb8'] for row in changed])),
              'identity_mean_change_rgb8': float(np.mean([row['editable_mean_change_rgb8'] for row in unchanged])),
              'identity_worst_mean_change_rgb8': max(row['editable_mean_change_rgb8'] for row in unchanged),
              'outside_max_change_rgb8': max(row['outside_max_change_rgb8'] for row in rows)}
    result['improvement'] = 1 - result['correction_after_rgb8'] / result['correction_before_rgb8']
    result['gates'] = {'correction': result['improvement'] >= limits['correction_improvement_min'],
                       'identity_mean': result['identity_mean_change_rgb8'] <= limits['identity_mean_change_max_rgb8'],
                       'identity_worst': result['identity_worst_mean_change_rgb8'] <= limits['identity_worst_mean_change_max_rgb8'],
                       'outside': result['outside_max_change_rgb8'] == limits['outside_max_change_rgb8']}
    result['passed'] = all(result['gates'].values())
    return result


def main():
    plan_path = ROOT / 'data/examples/body-photometric-plan-v2.json'
    plan = read(plan_path)
    assert plan['protocol'] == 'body-photometric-native-v1' and plan['strength'] == 1.
    for key in ('catalog', 'manifest', 'semantic_report'):
        assert digest(ROOT / plan[key]) == plan[key + '_sha256']
    for name, checksum in plan['code_sha256'].items():
        assert digest(ROOT / name) == checksum
    output = ROOT / 'runs/body-photometric-v2'
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    models = {}
    for name, module in plan['models'].items():
        folder = output / name
        folder.mkdir()
        gpu = BodyPhotometricCandidate(name, 'dml', profile_prefix=folder / 'profile')
        cpu = BodyPhotometricCandidate(name, 'cpu')
        rows, maximum_difference, zero_mask_difference, fallback_difference = [], 0., 0., None
        try:
            for case_index, case in enumerate(plan['cases']):
                data = ROOT / plan['data'] / case['id']
                for filename, checksum in case['files_sha256'].items():
                    assert digest(data / filename) == checksum
                target = np.array(Image.open(data / 'target.png').convert('RGB'))
                editable = np.array(Image.open(data / 'mask.png')) > 0
                mask = editable.astype(np.float32)
                variants = [('identity', 'target.png')] + [(variant, module + '-' + variant + '.png') for variant in ('negative', 'positive')]
                canvas = Image.new('RGB', (512 * 4, 548 * 3), '#20252b')
                draw = ImageDraw.Draw(canvas)
                for variant_index, (variant, filename) in enumerate(variants):
                    source = np.array(Image.open(data / filename).convert('RGB'))
                    source_float = source.astype(np.float32) / 255
                    begin = time.monotonic()
                    raw = gpu.predict(source_float, mask)
                    gpu_seconds = time.monotonic() - begin
                    begin = time.monotonic()
                    cpu_raw = cpu.predict(source_float, mask)
                    cpu_seconds = time.monotonic() - begin
                    difference = float(np.abs(raw - cpu_raw).max())
                    maximum_difference = max(maximum_difference, difference)
                    result = compose(source, raw, editable)
                    cpu_result = compose(source, cpu_raw, editable)
                    assert np.array_equal(compose(source, raw, editable, 0), source)
                    destination = folder / (case['id'] + '-' + variant)
                    np.save(str(destination) + '-raw.npy', raw, allow_pickle=False)
                    np.save(str(destination) + '-cpu-raw.npy', cpu_raw, allow_pickle=False)
                    Image.fromarray(result).save(str(destination) + '-result.png')
                    row = {'id': case['id'], 'variant': variant, 'input': filename,
                           'gpu_seconds': gpu_seconds, 'cpu_seconds': cpu_seconds,
                           'cpu_gpu_max_endpoint_difference': difference,
                           **measurements(source, target, result, raw, editable),
                           'cpu': measurements(source, target, cpu_result, cpu_raw, editable)}
                    rows.append(row)
                    panels = [('Input: ' + variant, source), ('Neural output', result), ('Synthetic target', target),
                              ('Abs change x8', np.minimum(np.abs(result.astype(np.int32) - source) * 8, 255).astype(np.uint8))]
                    for column, (title, pixels) in enumerate(panels):
                        draw.text((column * 512 + 10, variant_index * 548 + 10), title, fill='white')
                        canvas.paste(Image.fromarray(pixels), (column * 512, variant_index * 548 + 36))
                    if case_index == variant_index == 0:
                        zero = gpu.predict(source_float, np.zeros_like(mask))
                        zero_mask_difference = float(np.abs(zero - source_float).max())
                canvas.save(folder / (case['id'] + '-comparison.png'))
                print(json.dumps({'model': name, 'completed_case': case['id']}), flush=True)
            provider, fallback = gpu.device, gpu.fallback
        finally:
            gpu.close()
            cpu.close()
        # Exercise fallback after the main sessions close, with one DML session alive.
        if provider == 'dml':
            first = plan['cases'][0]
            data = ROOT / plan['data'] / first['id']
            source_float = np.array(Image.open(data / 'target.png').convert('RGB')).astype(np.float32) / 255
            mask = (np.array(Image.open(data / 'mask.png')) > 0).astype(np.float32)
            expected = np.load(folder / (first['id'] + '-identity-cpu-raw.npy'), allow_pickle=False)
            probe = BodyPhotometricCandidate(name, 'dml')
            original = probe._run
            calls = []

            def fail_once(inputs):
                calls.append(probe.device)
                if len(calls) == 1:
                    raise RuntimeError('Controlled DirectML execution failure.')
                return original(inputs)

            probe._run = fail_once
            recovered = probe.predict(source_float, mask)
            assert calls == ['dml', 'cpu'] and probe.device == 'cpu'
            fallback_difference = float(np.abs(recovered - expected).max())
            probe.close()
        events = [event for path in gpu.profile_paths for event in read(ROOT / path)]
        provider_counts = {provider: sum(event.get('args', {}).get('provider') == provider for event in events)
                           for provider in ('DmlExecutionProvider', 'CPUExecutionProvider')}
        models[name] = {'module': module, 'rows': rows, 'summary': summarize(rows, plan['gates']),
                        'cpu_summary': summarize([{**row, **row['cpu']} for row in rows], plan['gates']),
                        'device': provider, 'fallback': fallback, 'profile_provider_events': provider_counts,
                        'cpu_gpu_max_endpoint_difference': maximum_difference,
                        'zero_mask_max_difference': zero_mask_difference,
                        'controlled_failure_cpu_difference': fallback_difference,
                        'numerical_tolerance_passed': maximum_difference <= plan['cpu_gpu_max_absolute_tolerance'],
                        'files_sha256': {path.name: digest(path) for path in folder.iterdir() if path.is_file()}}
        print(json.dumps({'model': name, 'summary': models[name]['summary'], 'provider_events': provider_counts}), flush=True)
    result = {'completed': True, 'plan': plan, 'plan_sha256': digest(plan_path), 'models': models,
              'seconds': time.monotonic() - started, 'production_enabled': False,
              'new_training': False, 'professional_quality_verified': False, 'reserved_test_pixels_read': False}
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'completed': True, 'seconds': result['seconds']}))


if __name__ == '__main__':
    main()
