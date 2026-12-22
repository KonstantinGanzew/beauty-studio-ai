"""Evaluate eye containment on the existing 32 validation portraits, not sclera accuracy."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image

from beautystudio.face_parser import FaceParser
from beautystudio.faces import FaceEngine
from beautystudio.model_store import digest
from training.data import local_path
from training.periorbital import PeriorbitalCandidate, PeriorbitalSupport, predict_periorbital_support
from scripts.evaluate_eye_support import counts, aggregate
from scripts.review_periorbital import semantic_probability, write_parts, write_html


def evaluate(args):
    data = json.loads(args.manifest.read_text(encoding='utf-8'))
    rows = [row for row in data['samples'] if row['split'] == 'val']
    if len(rows) != 32 or len({row['subject_id'] for row in data['samples']}) != len(data['samples']):
        raise ValueError('Expected the complete subject-disjoint 32-image validation set.')
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.manifest, args.output / 'manifest-snapshot.json')
    for name in ('EasyPortrait-en.pdf', 'EasyPortrait-ru.pdf'):
        shutil.copyfile(Path('licenses') / name, args.output / name)
    model = PeriorbitalCandidate(args.model_dir, args.device)
    baseline = FaceParser(args.face_parser, args.device)
    faces = FaceEngine()
    records, figures = [], []
    root = args.manifest.resolve().parent
    source_files = ('training/periorbital.py', 'scripts/evaluate_periorbital.py', 'scripts/review_periorbital.py')
    source_hashes = {name: digest(Path(name)) for name in source_files}
    try:
        for index, row in enumerate(rows):
            image_path, label_path = local_path(root, row['image']), local_path(root, row['annotation'])
            if digest(image_path) != row['image_sha256'] or digest(label_path) != row['annotation_sha256']:
                raise ValueError('Validation data checksum mismatch.')
            with Image.open(image_path) as image:
                source = np.array(image.convert('RGB'))
            with Image.open(label_path) as image:
                labels = np.array(image)
            if labels.shape != source.shape[:2]:
                raise ValueError('Image and annotations must align.')
            started = time.perf_counter()
            landmarks = faces.landmarks(source)
            semantic = semantic_probability(baseline, source)
            prediction = predict_periorbital_support(source, landmarks, model)
            gated = prediction.candidate.copy()
            gated[semantic < .95] = 0
            protected = prediction.protected.copy()
            protected[semantic < .95] = 255
            opening = np.zeros(source.shape[:2], np.float32)
            sclera = np.zeros_like(opening)
            for part in prediction.parts:
                x0, y0, x1, y1 = part['bounds']
                area = np.s_[y0:y1, x0:x1]
                values = part['probabilities']
                np.maximum(opening[area], values[..., 2:5].sum(-1), out=opening[area])
                np.maximum(sclera[area], values[..., 2], out=sclera[area])
            record = {'subject_id': row['subject_id'], 'image_sha256': row['image_sha256'],
                      'annotation_sha256': row['annotation_sha256'], 'faces': len(landmarks),
                      'regions': len(prediction.parts), 'seconds': time.perf_counter() - started,
                      'opening_095': counts(opening >= .95, labels),
                      'baseline_opening_095': counts(semantic >= .95, labels),
                      'raw_sclera_inside_whole_eye_only': counts(sclera >= .95, labels),
                      'candidate_inside_whole_eye_only': counts(prediction.candidate > 0, labels),
                      'gated_candidate_inside_whole_eye_only': counts(gated > 0, labels),
                      'candidate_pixels': int((prediction.candidate > 0).sum()),
                      'gated_candidate_pixels': int((gated > 0).sum()),
                      'protected_overlap': int(((gated > 0) & (protected > 0)).sum())}
            records.append(record)
            if index < 8:
                folder = args.output / f'case-{index:02d}'
                folder.mkdir()
                displayed = PeriorbitalSupport(gated, protected, prediction.parts)
                local_records, local_figures = write_parts(source, displayed, folder)
                (folder / 'report.json').write_text(json.dumps({'regions': local_records, **record}, indent=2), encoding='utf-8')
                write_html(folder, local_figures)
                figures.append(f'<p><a href="case-{index:02d}/index.html">Кадр {index + 1}</a></p>'
                               + local_figures.replace('src="eye-', f'src="case-{index:02d}/eye-'))
            (args.output / 'partial.json').write_text(json.dumps({'completed': len(records), 'total': len(rows)}), encoding='utf-8')
            print(json.dumps({'completed': len(records), 'total': len(rows)}), flush=True)
        if source_hashes != {name: digest(Path(name)) for name in source_files}:
            raise ValueError('Experiment sources changed during evaluation.')
        summary = {key: aggregate([row[key] for row in records]) for key in ('opening_095', 'baseline_opening_095')}
        for key in ('raw_sclera_inside_whole_eye_only', 'candidate_inside_whole_eye_only', 'gated_candidate_inside_whole_eye_only'):
            total = aggregate([row[key] for row in records])
            summary[key] = {field: total[field] for field in ('tp', 'fp', 'skin_false_pixels')}
            summary[key]['fraction_inside_whole_eye'] = total['precision']
        summary['images_with_gated_candidate'] = sum(row['gated_candidate_pixels'] > 0 for row in records)
        summary['protected_overlap'] = sum(row['protected_overlap'] for row in records)
        report = {'protocol': 'nahass-eye-containment-validation-v1', 'validation_images': len(rows),
                  'manifest_sha256': digest(args.manifest), 'model_sha256': model.card['sha256'],
                  'baseline_sha256': baseline.card['sha256'], 'source_hashes_at_run': source_hashes,
                  'providers': model.session.get_providers(), 'fallback': model.fallback,
                  'summary': summary, 'per_image': records, 'training_performed': False,
                  'test_inference_performed': False, 'sclera_accuracy_measured': False,
                  'vessel_detection': False, 'rgb_processing_performed': False,
                  'production_enabled': False,
                  'limits': 'Reference labels contain whole eyes, not separate sclera/iris/vessels. '
                  'Containment is not sclera precision; these reused validation portraits are not an independent final test.'}
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        write_html(args.output, ''.join(figures), 'Проверены все 32 validation-кадра. Разметки склеры/сосудов здесь нет.')
        print(json.dumps({'summary': summary, 'sclera_accuracy_measured': False}))
        return report
    finally:
        faces.close()
        model.close()
        baseline.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--face-parser', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto', 'cpu'], default='auto')
    evaluate(parser.parse_args())
