"""Export a trained, explicitly research-only vessel checkpoint for inspection."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from beautystudio.model_store import ROOT, digest
from .vessel_network import ARCHITECTURE, VesselNet
from .vessel_contrast import ARCHITECTURE as CONTRAST_ARCHITECTURE, ContrastVesselNet


def load_network(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = state['configuration']
    if (config['architecture'] not in (ARCHITECTURE, CONTRAST_ARCHITECTURE) or config['production_enabled'] is not False
            or config['expert_verified'] is not False or state['step'] < 1):
        raise ValueError('Expected a trained partial-label research checkpoint.')
    sources = ['training/vessel_network.py', 'training/vessel_annotations.py', 'training/train_vessels.py']
    if 'objective' in config:
        sources.extend(('training/vessel_contrast.py', 'training/vessel_experiments.py'))
    if set(config['source_hashes_at_run']) != set(sources):
        raise ValueError('Unexpected training source dependency list.')
    for name in sources:
        if digest(ROOT / name) != config['source_hashes_at_run'][name]:
            raise ValueError('Restore the training source snapshot before exporting this checkpoint.')
    model = ContrastVesselNet() if config['architecture'] == CONTRAST_ARCHITECTURE else VesselNet()
    if any(not torch.isfinite(value).all() for value in state['model'].values()):
        raise ValueError('Non-finite checkpoint parameters.')
    model.load_state_dict(state['model'], strict=True)
    return model.eval(), state


class Probabilities(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, image):
        return self.network(image).sigmoid()


def export(checkpoint, output):
    torch.set_num_threads(4)
    network, state = load_network(checkpoint)
    source = checkpoint.parent
    for filename, key in [('source-manifest.json', 'manifest_sha256'), ('partial-annotations.json', 'annotation_sha256')]:
        if digest(source / filename) != state['configuration'][key]:
            raise ValueError('Training data provenance mismatch.')
    output.mkdir(parents=True, exist_ok=False)
    model = Probabilities(network).eval()
    path = output / 'vessels.onnx'
    example = torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(19)) * 2 - 1
    with torch.inference_mode():
        torch.onnx.export(model, example, str(path), input_names=['image'], output_names=['probabilities'],
                          opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path), full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    checks = []
    for seed in (19, 2026):
        image = np.random.default_rng(seed).uniform(-1, 1, (1, 3, 256, 256)).astype(np.float32)
        with torch.inference_mode():
            expected = model(torch.from_numpy(image)).numpy()
        actual = session.run(['probabilities'], {'image': image})[0]
        difference = float(np.abs(expected - actual).max())
        if actual.shape != (1, 1, 256, 256) or not np.isfinite(actual).all() or difference > 1e-4:
            raise ValueError('Vessel PyTorch/ONNX equivalence failed.')
        checks.append({'seed': seed, 'max_absolute_error': difference})
    for name in ('source-manifest.json', 'partial-annotations.json'):
        shutil.copyfile(source / name, output / name)
    note = (f"Beauty Studio AI: original {state['configuration']['parameters']}-parameter CNN trained on sparse, non-expert labels.\n"
            'Source photograph credits and license links: source-manifest.json. '
            'Derived annotation terms: partial-annotations.json.\n'
            'Rnbc and ROTFLOLEB: CC BY-SA 3.0; Dzenanz: public domain; '
            'validation Ard0 / Ardo191: public domain. Qirille CC BY-SA 4.0 source is reserved, unused by this model.\n'
            'The selected checkpoint is supplied for local research inspection only. '
            'Export is not a quality pass or a production redistribution clearance. '
            'No medical use, RGB correction, identity recognition, or production module registration.\n')
    (output / 'ATTRIBUTION.txt').write_text(note, encoding='utf-8')
    card = {'format_version': 1, 'architecture': state['configuration']['architecture'], 'filename': path.name,
            'bytes': path.stat().st_size, 'sha256': digest(path), 'source_checkpoint_sha256': digest(checkpoint),
            'checkpoint_step': state['step'], 'checkpoint_filename': checkpoint.name,
            'checkpoint_selection': 'Explicit supplied trained checkpoint, not a quality-gate promotion.',
            'configuration': state['configuration'], 'input_shape': [1, 3, 256, 256], 'input_range': [-1, 1],
            'output_shape': [1, 1, 256, 256], 'preprocessing': 'Native RGB8; pad bottom/right reflect to 256, /127.5-1.',
            'torch_onnx_checks': checks, 'training_performed': True, 'expert_verified': False,
            'production_enabled': False, 'redistributable_production_bundle': False,
            'professional_quality_evaluated': False, 'rgb_processing_performed': False,
            'documents': {name: digest(output / name) for name in
                          ('source-manifest.json', 'partial-annotations.json', 'ATTRIBUTION.txt')}}
    (output / 'model-card.json').write_text(json.dumps(card, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({key: card[key] for key in ('sha256', 'bytes', 'checkpoint_step', 'torch_onnx_checks')}))
    return card


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.output)
