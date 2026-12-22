"""Freeze a diagnostic, not a threshold search or automatic Heal release."""
import json

from beautystudio.model_store import ROOT, digest


def main():
    previous_path = ROOT / 'runs/scin-input-augmentation-v1/report.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    paths = ['training/skin_semantics.py', 'scripts/evaluate_skin_semantics.py',
             'training/partial_skin.py', 'training/data.py', 'training/train_partial_skin.py',
             'beautystudio/engines.py', 'beautystudio/face_parser.py', 'training/hair_analysis.py']
    assets = ['models/manifest.json', 'models/selfie_multiclass_256x256.tflite',
              'models/face_parser/model-card.json', 'models/face_parser/easyportrait-fpn-1024.onnx',
              '.artifacts/hair-model-audit-v1/hair_segmenter.tflite']
    manifest_path = ROOT / previous['plan']['manifest']
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert digest(manifest_path) == previous['manifest_sha256']
    for row in manifest['samples']:
        assert digest(ROOT / row['source_image']) == row['source_image_sha256']
    body = {'protocol': 'scin-semantic-restrictions-v1',
            'source_report': previous_path.relative_to(ROOT).as_posix(),
            'source_report_sha256': digest(previous_path),
            'manifest': previous['plan']['manifest'], 'manifest_sha256': digest(manifest_path),
            'gates': previous['plan']['gates'], 'detector_threshold': .5, 'skin_threshold': .55,
            'hair_exclusion_threshold': .5, 'device': 'cpu', 'context': 'full original source image',
            'hair_model': '.artifacts/hair-model-audit-v1/hair_segmenter.tflite',
            'variants': ['detector', 'skin', 'hair', 'skin_hair', 'detail_hair'],
            'selection': 'No fitted parameters, threshold tuning or choice of a winning variant. Report every variant.',
            'purpose': 'Measure whether existing neural semantic masks remove known false positives and how many known true positives they also remove.',
            'limits': 'Sparse assistant drafts, 17 train and 3 reused development crops. Semantic intersections cannot recover missed defects. Not an independent or expert quality test.',
            'expert_verified': False, 'independent_test': False, 'production_enabled': False,
            'new_training': False, 'reserved_test_pixels_read': False,
            'code_sha256': {name: digest(ROOT / name) for name in paths},
            'assets_sha256': {name: digest(ROOT / name) for name in assets}}
    path = ROOT / 'data/examples/scin-semantic-restrictions-plan-v1.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(body, stream, indent=2)
    print(json.dumps({'plan': path.relative_to(ROOT).as_posix(), 'sha256': digest(path)}))


if __name__ == '__main__':
    main()
