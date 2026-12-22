"""Strictly load the published six-class ResNet101 and export local research ONNX."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from beautystudio.model_store import digest
from .acquire_periorbital import ASSETS
from .periorbital import (ARCHITECTURE, CHECKPOINT_BYTES, CHECKPOINT_SHA256, CLASSES,
                         MODEL_REPOSITORY, MODEL_REVISION, SOURCE_REVISION)


def load_network(checkpoint):
    if checkpoint.stat().st_size != CHECKPOINT_BYTES or digest(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Only the pinned publisher combine.pth checkpoint is supported.')
    from torchvision.models.segmentation import deeplabv3_resnet101
    model = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=True, num_classes=21)
    # This is the publisher's custom head, not torchvision's default ASPP head.
    model.classifier = nn.Sequential(nn.Conv2d(2048, 256, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(256), nn.ReLU(), nn.Conv2d(256, 6, 1))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if len(state) != 640 or any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Unexpected or non-finite checkpoint state.')
    model.load_state_dict(state, strict=True)
    return model.eval()


class Probabilities(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, image):
        return self.network(image)['out'].softmax(1)


def export(source, output):
    license_path = source / 'LICENSE'
    publisher_card = source / 'hf-readme.md'
    for name in ('LICENSE', 'hf-readme.md'):
        if (source / name).stat().st_size != ASSETS[name][1] or digest(source / name) != ASSETS[name][2]:
            raise ValueError('Retain the exact pinned publisher license and model card.')
    if output.exists():
        raise ValueError('Use a new model export directory.')
    torch.set_num_threads(4)
    network = load_network(source / 'combine.pth')
    output.mkdir(parents=True)
    model = Probabilities(network).eval()
    path = output / 'periorbital.onnx'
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
        if actual.shape != (1, 6, 256, 256) or not np.isfinite(actual).all() or difference > 1e-4:
            raise ValueError('Periorbital PyTorch/ONNX equivalence failed.')
        checks.append({'seed': seed, 'max_absolute_error': difference})
    shutil.copyfile(license_path, output / 'UPSTREAM-LICENSE.txt')
    shutil.copyfile(publisher_card, output / 'UPSTREAM-MODEL-CARD.md')
    note = ('Original: George R. Nahass and collaborators, Artificial Intelligence In Ophthalmology, 2024.\n'
            'Code https://github.com/aiolab/periorbital-dataset/tree/' + SOURCE_REVISION + '\n'
            'Weights https://huggingface.co/' + MODEL_REPOSITORY + '/tree/' + MODEL_REVISION + '\n'
            'Paper: Open-Source Periorbital Segmentation Dataset for Ophthalmic Applications; '
            'DOI 10.1016/j.xops.2025.100757, arXiv:2409.20407.\n'
            'The publisher labels code and model weights MIT. Underlying CFD/CelebAMask-HQ images '
            'have separate non-commercial terms; their photos are not downloaded here. '
            'Production distribution rights are not asserted by this research export.\n'
            'Adaptation: strict loading of all 640 state entries using torchvision; '
            'export primary six-class logits with softmax, no auxiliary output, no additional weights download. '
            'No medical measurements, geometric editing, or vessel removal.\n')
    (output / 'ATTRIBUTION.txt').write_text(note, encoding='utf-8')
    card = {'format_version': 1, 'architecture': ARCHITECTURE, 'filename': path.name,
            'bytes': path.stat().st_size, 'sha256': digest(path), 'classes': CLASSES,
            'source_checkpoint_sha256': CHECKPOINT_SHA256, 'model_revision': MODEL_REVISION,
            'source_revision': SOURCE_REVISION, 'state_entries_loaded_strictly': 640,
            'input_shape': [1, 3, 256, 256], 'output_shape': [1, 6, 256, 256], 'input_range': [-1, 1],
            'preprocessing': 'PIL RGB bicubic 256 square; uint8 /255, subtract .5, divide .5.',
            'architecture_note': 'Dilated ResNet101 with publisher Conv3x3/BN/ReLU/Conv1x1 head; no ASPP.',
            'torch_onnx_checks': checks, 'publisher_weights_license': 'MIT',
            'training_performed': False, 'vessel_detection': False, 'production_enabled': False,
            'redistributable_production_bundle': False, 'professional_quality_evaluated': False,
            'documents': {name: digest(output / name) for name in
                          ('UPSTREAM-LICENSE.txt', 'UPSTREAM-MODEL-CARD.md', 'ATTRIBUTION.txt')}}
    (output / 'model-card.json').write_text(json.dumps(card, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({key: card[key] for key in ('sha256', 'bytes', 'torch_onnx_checks')}))
    return card


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
