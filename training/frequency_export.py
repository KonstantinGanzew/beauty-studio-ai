"""Strict DeepFSPIS transfer and ONNX export; the upstream raw learned mask path."""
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
from training.fspis_adjuster import Adjuster
from training.fspis_smoother import Smoother

CHECKPOINTS = {'checkpoints-adjuster.pth': ('icnn', 95, 1915655, '39296bb607007ffb3da8f85395a3fb6441dd02579d9ae295520ee5e71f95c008'),
               'checkpoints-smoother.pth': ('model', 442, 6649835, '9cb54cc0a9af01fceb86fcb877c0cae9c87860fb53192cc61c37bcd94dab7235')}


class FrequencyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjuster, self.smoother = Adjuster(), Smoother()

    def forward(self, image, level):
        edges = self.adjuster(image, level)
        return self.smoother(image, edges), edges


def load_network(directory):
    model = FrequencyNetwork().eval()
    for (name, (key, entries, size, sha)), component in zip(CHECKPOINTS.items(), (model.adjuster, model.smoother), strict=True):
        path = directory / name
        if path.stat().st_size != size or digest(path) != sha:
            raise ValueError('Pinned DeepFSPIS checkpoint mismatch.')
        state = torch.load(path, map_location='cpu', weights_only=True)[key]
        if len(state) != entries or not all(torch.isfinite(value).all() for value in state.values()):
            raise ValueError('Invalid DeepFSPIS state.')
        component.load_state_dict(state, strict=True)
    return model


def export(source, output):
    torch.set_num_threads(4)
    model = load_network(source)
    output.mkdir(parents=True, exist_ok=False)
    example = torch.from_numpy(np.random.default_rng(42).uniform(0, 1, (1, 3, 512, 512)).astype(np.float32))
    path = output / 'deepfspis.onnx'
    with torch.inference_mode():
        torch.onnx.export(model, (example, torch.tensor([.5])), path, input_names=['image', 'level'],
                          output_names=['base', 'edges'], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    checks = []
    with torch.inference_mode():
        for value in (.2, .5, .9, 1.):
            level = np.array([value], np.float32)
            expected = model(example, torch.from_numpy(level))
            actual = session.run(['base', 'edges'], {'image': example.numpy(), 'level': level})
            errors = [float(np.abs(a.numpy() - b).max()) for a, b in zip(expected, actual, strict=True)]
            if max(errors) > .001:
                raise ValueError('DeepFSPIS Torch/ONNX tolerance exceeded.')
            checks.append({'level': value, 'base_max_error': errors[0], 'edges_max_error': errors[1]})
    for name in ('LICENSE', 'README.md', 'batch_inference.py', 'models-__init__.py'):
        shutil.copyfile(source / name, output / name)
    card = {'format_version': 1, 'architecture': 'deepfspis-raw-mask-v1', 'filename': path.name,
            'sha256': digest(path), 'bytes': path.stat().st_size, 'input_shape': [1, 3, 512, 512],
            'level_range': [.2, 1.], 'rgb_range': [0, 1], 'clipped_output': False,
            'source_revision': 'f59d9d8baca876544abb157524db9fa5b628abd3',
            'source_checkpoints': {name: row[3] for name, row in CHECKPOINTS.items()},
            'strict_state_entries': 537, 'parameters': sum(p.numel() for p in model.parameters()),
            'torch_onnx_checks': checks, 'training_performed': False, 'production_enabled': False,
            'license': 'MIT; Copyright (c) 2022 Mingjia Li',
            'inference_path': 'Raw learned adjuster mask as used by upstream batch_inference.py, without heuristic component drop.',
            'source_hashes': {name: digest(ROOT / name) for name in
                              ('training/fspis_adjuster.py', 'training/fspis_smoother.py', 'training/frequency_export.py')},
            'limitations': ['Generic structure smoothing, not trained on Beauty texture/base labels.',
                            'Native tiling changes the spatial context of InstanceNorm/channel attention.',
                            'Exact residual reconstruction does not prove a good structure/texture split.']}
    (output / 'model-card.json').write_text(json.dumps(card, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({key: card[key] for key in ('sha256', 'bytes', 'parameters', 'strict_state_entries', 'torch_onnx_checks')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
