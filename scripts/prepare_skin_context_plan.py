"""Freeze native halo comparisons before running the detector."""
import json

from beautystudio.model_store import ROOT, digest
from training.skin_context import VARIANTS


def main():
    previous_path = ROOT / 'runs/scin-input-augmentation-v1/report.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    checkpoint = previous_path.parent / 'selected-tail.pt'
    assert digest(checkpoint) == previous['files_sha256']['selected-tail.pt']
    manifest_path = ROOT / previous['plan']['manifest']
    assert digest(manifest_path) == previous['manifest_sha256']
    body = {'protocol': 'scin-native-context-v1',
            'manifest': previous['plan']['manifest'], 'manifest_sha256': digest(manifest_path),
            'source_report': previous_path.relative_to(ROOT).as_posix(), 'source_report_sha256': digest(previous_path),
            'checkpoint': checkpoint.relative_to(ROOT).as_posix(), 'checkpoint_sha256': digest(checkpoint),
            'model_source': previous['plan']['model_source'], 'selected_training_step': previous['selected_step'],
            'variants': {name: {'mode': mode, 'halo': halo} for name, (mode, halo) in VARIANTS.items()},
            'gates': previous['plan']['gates'], 'threshold': .5, 'device': 'cuda', 'cpu_check_variant': 'source192',
            'baseline_reproduction_max_probability_difference': 0.000001,
            'geometry': '384px original center; 64px or 192px halo preserves the six stride-2 stages phase. Native RGB8, no resize. Reflect only at true source boundaries, or reflect crop for the matched padding control.',
            'measurements': 'All known pixels, 64px edge band and remaining interior; labels unchanged; unknown excluded.',
            'selection': 'No variant selection, model retraining, threshold tuning or semantic clipping. Report every comparison.',
            'limitations': 'Sparse assistant drafts; 17 training and 3 reused development crops. Earlier validation selected this checkpoint. Not an independent-person test or professional retouch evaluation.',
            'new_training': False, 'expert_verified': False, 'independent_test': False,
            'production_enabled': False, 'reserved_test_pixels_read': False,
            'code_sha256': {name: digest(ROOT / name) for name in (
                'training/skin_context.py', 'scripts/evaluate_skin_context.py', 'training/skin_transfer.py',
                'training/partial_skin.py', 'training/data.py', 'training/blemish_candidate.py',
                'training/blemish_network.py', 'training/train_partial_skin.py')}}
    target = ROOT / 'data/examples/scin-native-context-plan-v1.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(body, stream, indent=2)
    print(json.dumps({'plan': target.relative_to(ROOT).as_posix(), 'sha256': digest(target)}))


if __name__ == '__main__':
    main()
