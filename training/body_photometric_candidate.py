"""Local research adapter for two separately pinned body-retouch ONNX models."""
import json

import onnxruntime as ort

from beautystudio.model_store import ROOT, digest
from .pixelmaster_candidate import PixelMasterCandidate

CATALOG_SHA256 = '4487d384b79de5922881cda5abd58fbe6bc896b703a51da4826b1ce333dcc15c'
NAMES = ('body_neutral_gray', 'body_skin_unify')


class BodyPhotometricCandidate(PixelMasterCandidate):
    def __init__(self, name, device='auto', profile_prefix=None):
        if name not in NAMES or device not in ('auto', 'cpu', 'dml'):
            raise ValueError('Unknown body research model or device.')
        path = ROOT / 'data/examples/body-photometric-assets-v1.json'
        if digest(path) != CATALOG_SHA256:
            raise ValueError('Pinned body model catalog changed.')
        catalog = json.loads(path.read_text(encoding='utf-8'))
        row = next(item for item in catalog['assets'] if item['name'] == name)
        self.path = ROOT / row['path']
        metadata_path = ROOT / row['metadata']
        if (self.path.stat().st_size != row['bytes'] or digest(self.path) != row['sha256']
                or digest(metadata_path) != row['metadata_sha256']):
            raise ValueError('Body weights or metadata changed.')
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if metadata['onnx_sha256'] != row['sha256']:
            raise ValueError('Metadata identifies another model.')
        self.name, self.channels, self.weight_sha256 = name, 4, row['sha256']
        self.session, self.fallback = None, None
        self.profile_prefix = str(profile_prefix) if profile_prefix else None
        self.profile_paths = []
        self.device = 'dml' if device != 'cpu' and 'DmlExecutionProvider' in ort.get_available_providers() else 'cpu'
        if device == 'dml' and self.device == 'cpu':
            self.fallback = 'DirectML unavailable; loaded CPU.'
        try:
            self._load(self.device)
        except Exception as error:
            if self.device != 'dml':
                raise
            self.fallback = 'DirectML initialization failed: ' + type(error).__name__
            self._to_cpu()
