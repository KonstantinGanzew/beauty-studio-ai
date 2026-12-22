import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from beautystudio.face_parser import FaceParser
from scripts.install_face_parser import FILES, install


def test_gpu_inference_failure_retries_cpu_and_reports_fallback():
    parser = FaceParser.__new__(FaceParser)
    parser.fallback = None
    def failed(*args):
        raise RuntimeError('GPU unavailable')
    parser.session = SimpleNamespace(run=failed, get_providers=lambda: ['DmlExecutionProvider'])
    calls = []
    def create(gpu):
        calls.append(gpu)
        return SimpleNamespace(run=lambda *args: [np.ones((1, 8, 256, 256), np.float32)])
    parser.create_session = create
    logits = parser.logits(np.full((32, 32, 3), 100, np.uint8))
    assert logits.shape == (256, 256, 8) and calls == [False]
    assert 'using CPU' in parser.fallback


@pytest.mark.parametrize('bad_member', [True, False])
def test_invalid_optional_bundle_preserves_existing_model(tmp_path, bad_member):
    destination = tmp_path / 'models/face_parser'
    destination.mkdir(parents=True)
    existing = destination / 'model-card.json'
    existing.write_text('existing data')
    path = tmp_path / 'bundle.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        if bad_member:
            archive.writestr('../outside.txt', 'unexpected')
        else:
            for name in set(FILES) | {'model-card.json', 'ATTRIBUTION.json'}:
                archive.writestr(name, 'invalid contents')
    with pytest.raises(ValueError, match='Unexpected|checksum'):
        install(path, destination)
    assert existing.read_text() == 'existing data'
    assert sorted(item.name for item in destination.parent.iterdir()) == ['face_parser']
    assert not (tmp_path / 'outside.txt').exists()
