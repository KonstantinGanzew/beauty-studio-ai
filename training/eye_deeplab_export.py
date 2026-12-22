"""Export a pinned eye-segmentation candidate, with explicit unverified MATLAB parity."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch

from beautystudio.model_store import digest
from .eye_deeplab import MAT_MODELS, REVISION, UPSTREAM, load_eye_network

DOCUMENTS = {
    'LICENSE': 'a55d43eadae851fcde8171695a4a046877f41e822d213e4dab7c6a57014f6970',
    'README.md': 'f9a38a71a3a19ffc92206329701d62d78f3312a1bc1d52a6799c39234054ccb6',
}


def export(source, output, kind):
    for name, checksum in DOCUMENTS.items():
        if digest(source / name) != checksum:
            raise ValueError('Keep the original pinned publisher license and README.')
    if output.exists():
        raise ValueError('Use a new candidate output directory.')
    torch.set_num_threads(4)
    model = load_eye_network(source / 'code' / f'{kind}_deeplabv3+.mat', kind)
    output.mkdir(parents=True)
    path = output / 'eye-segmentation.onnx'
    generator = torch.Generator().manual_seed(19)
    example = torch.rand(1, 3, 256, 256, generator=generator) * 255
    with torch.inference_mode():
        torch.onnx.export(model, example, str(path), input_names=['image'], output_names=['probabilities'],
                          opset_version=17, dynamo=False)
    onnx.checker.check_model(str(path), full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    checks = []
    for seed in (19, 2026):
        image = np.random.default_rng(seed).uniform(0, 255, (1, 3, 256, 256)).astype(np.float32)
        with torch.inference_mode():
            expected = model(torch.from_numpy(image)).numpy()
        actual = session.run(['probabilities'], {'image': image})[0]
        difference = float(np.abs(expected - actual).max())
        if actual.shape != (1, 2, 256, 256) or not np.isfinite(actual).all() or difference > 1e-4:
            raise ValueError('PyTorch/ONNX equivalence failed.')
        checks.append({'seed': seed, 'max_absolute_error': difference})
    for name in DOCUMENTS:
        shutil.copyfile(source / name, output / ('UPSTREAM-' + name))
    note = (
        'Original: George Nousias and collaborators, 2022; ' + UPSTREAM + '\n'
        'Revision: ' + REVISION + '\n'
        'Reference: Video-based eye blink identification and classification, '
        'IEEE JBHI, DOI 10.1109/JBHI.2022.3153407.\n'
        'Retain the original MIT LICENSE and the separate README conditions. '
        'The README permits academic/non-academic use and requests as-is code redistribution with attribution.\n'
        'Local research conversion: read network properties only, preserve learned arrays, '
        'translate layer operations to PyTorch/ONNX; omit training-only classification loss. '
        'The source MATLAB workspace and its embedded sample image/path data are not exported.\n'
        'MATLAB runtime parity and professional retouch quality have not been verified. '
        'This candidate is not a distributable production model bundle.\n'
    )
    (output / 'ATTRIBUTION.txt').write_text(note, encoding='utf-8')
    card = {
        'format_version': 1, 'architecture': 'nousias-mobilenetv2-deeplab-v1', 'kind': kind,
        'filename': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path),
        'source': UPSTREAM, 'revision': REVISION, 'source_mat_sha256': MAT_MODELS[kind]['sha256'],
        'input_shape': [1, 3, 256, 256], 'output_shape': [1, 2, 256, 256],
        'input': 'float32 RGB [0,255]; zscore normalization is inside the graph',
        'foreground_channel': 0, 'classes_in_source': ['Iris', 'Background'],
        'foreground_meaning': 'iris' if kind == 'iris' else 'eye opening (iris and sclera)',
        'upstream_postprocessing': 'Not included: disk closing radius 10 and MATLAB resize.',
        'graph': model.summary, 'torch_onnx_checks': checks,
        'matlab_runtime_equivalence_verified': False, 'professional_quality_evaluated': False,
        'production_enabled': False, 'redistributable_production_bundle': False,
        'documents': {name: digest(output / name) for name in ('UPSTREAM-LICENSE', 'UPSTREAM-README.md', 'ATTRIBUTION.txt')},
    }
    (output / 'model-card.json').write_text(json.dumps(card, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'kind': kind, 'bytes': card['bytes'], 'sha256': card['sha256'],
                      'torch_onnx_checks': checks, 'matlab_runtime_equivalence_verified': False}))
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--kind', choices=list(MAT_MODELS), required=True)
    args = parser.parse_args()
    export(args.source, args.output, args.kind)


if __name__ == '__main__':
    main()
