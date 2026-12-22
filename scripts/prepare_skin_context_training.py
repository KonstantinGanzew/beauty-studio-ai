"""Freeze one contextual-training hypothesis after the native-context diagnosis."""
import json

from beautystudio.model_store import ROOT, digest


def main():
    control_path = ROOT / 'runs/scin-input-augmentation-v1/report.json'
    control = json.loads(control_path.read_text(encoding='utf-8'))
    context_path = ROOT / 'runs/scin-native-context-v1/report.json'
    context = json.loads(context_path.read_text(encoding='utf-8'))
    assert context['completed'] and context['plan']['checkpoint_sha256'] == control['files_sha256']['selected-tail.pt']
    body = {key: control['plan'][key] for key in ('manifest', 'manifest_sha256', 'model_source', 'trainable_parameters',
            'learning_rate', 'weight_decay', 'steps', 'evaluate_every', 'seed', 'gates', 'threshold', 'views', 'optimizer')}
    body.update(protocol='scin-context-training-v1', halo=192,
                control_report=control_path.relative_to(ROOT).as_posix(), control_report_sha256=digest(control_path),
                context_report=context_path.relative_to(ROOT).as_posix(), context_report_sha256=digest(context_path),
                cached_full_logit_tolerance=0.0001, control_probability_tolerance=0.000001,
                selected_cached_probability_tolerance=0.0001,
                method='Start from the same published model. Same 17 cases, five views, optimizer, RNG schedule and 2000 steps as the previous augmented experiment. Transform the 768px native-context window, train only on known central 384px labels.',
                cache='Capture the true full-window frozen network feature before dc_images_2. Retain the central 192x192 feature plus its one-pixel convolution halo. Crop the decoded output, not the input halo. All BatchNorm running statistics frozen.',
                comparison='Previous crop-trained augmented checkpoint evaluated with source192 context, reused after reproducing its full-size tail predictions. Published initial baseline and selected new model also evaluated with source192.',
                selection='Minimum original-context development balanced BCE at steps 0,100,...,2000; earliest tie. No threshold tuning.',
                expert_verified=False, independent_test=False, production_enabled=False,
                limitations='Adaptive hypothesis after prior development results on the same three crops. Sparse assistant draft labels. Not an independent or professional quality test.',
                code_sha256={name: digest(ROOT / name) for name in (
                    'training/train_skin_contextual.py', 'training/skin_context_decoder.py', 'training/skin_context.py',
                    'training/skin_augmentation.py', 'training/partial_skin.py', 'training/data.py',
                    'training/skin_transfer.py', 'training/train_partial_skin.py', 'training/blemish_candidate.py',
                    'training/blemish_network.py')})
    target = ROOT / 'data/examples/scin-context-training-plan-v1.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(body, stream, indent=2)
    print(json.dumps({'plan': target.relative_to(ROOT).as_posix(), 'sha256': digest(target)}))


if __name__ == '__main__':
    main()
