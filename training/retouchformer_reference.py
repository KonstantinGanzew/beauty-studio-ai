"""Pinned third-party reference evaluation; never imported by the Photoshop service.

The upstream code has no confirmed redistribution license. It remains in the
separate caller-supplied audit directory, outside the source distribution.
"""
import ast
import importlib.util
import json
from pathlib import Path
import platform
import sys

import numpy as np

from beautystudio.model_store import ROOT, digest

CATALOG = ROOT / 'data/examples/retouchformer-audit-assets-v1.json'


def without_unused_gui_import(source, symbol):
    tree = ast.parse(source)
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'turtle']
    if (len(imports) != 1 or len(imports[0].names) != 1 or imports[0].names[0].name != symbol
            or imports[0].names[0].asname is not None
            or any(isinstance(node, ast.Name) and node.id == symbol for node in ast.walk(tree))):
        raise ValueError('Expected exactly one unused GUI import in the pinned reference.')
    tree.body.remove(imports[0])
    return tree


def verify_assets(directory, catalog_path=CATALOG):
    catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
    directory = directory.resolve()
    for row in catalog['assets']:
        path = (directory / row['path']).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError('Missing or escaping reference asset: ' + row['path'])
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Pinned reference asset changed: ' + row['path'])
    return catalog


def padded_input(rgb):
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 32 or max(rgb.shape[:2]) > 512):
        raise ValueError('Reference evaluation expects RGB8 patches of 32..512 pixels.')
    height, width = rgb.shape[:2]
    top, left = (512-height)//2, (512-width)//2
    padded = np.pad(rgb, ((top, 512-height-top), (left, 512-width-left), (0, 0)), mode='reflect')
    return padded, (top, left, height, width)


def output_rgb(prediction, bounds):
    if prediction.shape != (1, 3, 512, 512) or not np.isfinite(prediction).all():
        raise ValueError('Invalid reference model output.')
    top, left, height, width = bounds
    image = prediction[0].transpose(1, 2, 0)[top:top+height, left:left+width]
    return np.clip(np.round((image+1)*127.5), 0, 255).astype(np.uint8)


class RetouchFormerReference:
    def __init__(self, directory, device='cpu'):
        import torch

        if platform.system() != 'Windows' or device not in ('cpu', 'cuda'):
            raise ValueError('This audited loader supports Windows CPU/CUDA only.')
        if device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable; select CPU explicitly.')
        self.directory = Path(directory).resolve()
        self.catalog = verify_assets(self.directory)
        reference = self.directory / 'reference'
        existing = sys.modules.get('model')
        if existing and str(reference / 'model') not in list(getattr(existing, '__path__', [])):
            raise ValueError('Run the reference evaluator in a separate Python process.')
        sys.path.insert(0, str(reference))
        try:
            for name, symbol in (('model.gpen_model', 'up'), ('model.RetouchFormer', 'st')):
                path = reference / (name.replace('.', '/') + '.py')
                tree = without_unused_gui_import(path.read_text(encoding='utf-8'), symbol)
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                exec(compile(tree, str(path), 'exec'), module.__dict__)
            self.model = module.InpaintGenerator().eval()
        finally:
            sys.path.remove(str(reference))
        state = torch.load(self.directory / 'gen_best.pth', map_location='cpu', weights_only=True)
        if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
            raise ValueError('Expected a tensor-only model state.')
        self.model.load_state_dict(state, strict=True)
        self.state_entries = len(state)
        self.parameters = sum(value.numel() for value in self.model.parameters())
        del state
        self.device = device
        self.model.to(device)

    def predict(self, rgb):
        import torch

        padded, bounds = padded_input(rgb)
        tensor = torch.from_numpy(padded.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device).float()/127.5-1
        with torch.inference_mode():
            output, _ = self.model(tensor)
            prediction = output.cpu().numpy()
        return output_rgb(prediction, bounds)
