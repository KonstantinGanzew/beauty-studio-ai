import json

import numpy as np
from PIL import Image
import pytest

from beautystudio.imaging import composite, save_rgb
from beautystudio.model_store import digest
from scripts.retouch_document import verify_review


def fixture(tmp_path):
    source = np.full((13, 17, 3), 12345, np.uint16)
    effect = source.copy()
    effect[4:8, 6:10] += 101
    mask = np.zeros((13, 17), np.uint8)
    mask[4:8, 6:10] = 128
    save_rgb(tmp_path / 'input.png', source)
    save_rgb(tmp_path / 'effect.png', effect)
    save_rgb(tmp_path / 'result.png', composite(source, effect, mask, .5))
    Image.fromarray(mask).save(tmp_path / 'mask.png')
    protected = np.zeros_like(mask)
    protected[:2] = 255
    Image.fromarray(protected).save(tmp_path / 'protected.png')
    report = {'protocol': 'retouchformer-native-image-v1', 'source_sha256': digest(tmp_path / 'input.png'),
              'shape': list(source.shape), 'dtype': 'uint16', 'inference': {'strength': .5},
              'files_sha256': {name: digest(tmp_path / name) for name in ('effect.png', 'result.png', 'mask.png', 'protected.png')}}
    (tmp_path / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    return report


def test_document_verifier_accepts_exact_rgb16_soft_mask_composition(tmp_path):
    fixture(tmp_path)
    paths = verify_review(tmp_path / 'input.png', tmp_path)
    assert paths['dtype'] == 'uint16' and paths['strength'] == .5


def test_document_verifier_rejects_modified_file_before_photoshop(tmp_path):
    fixture(tmp_path)
    (tmp_path / 'mask.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed: mask'):
        verify_review(tmp_path / 'input.png', tmp_path)


def test_document_verifier_checks_pixels_even_when_report_hashes_match(tmp_path):
    report = fixture(tmp_path)
    Image.fromarray(np.full((13, 17), 255, np.uint8)).save(tmp_path / 'protected.png')
    report['files_sha256']['protected.png'] = digest(tmp_path / 'protected.png')
    (tmp_path / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    with pytest.raises(ValueError, match='violates its mask'):
        verify_review(tmp_path / 'input.png', tmp_path)
