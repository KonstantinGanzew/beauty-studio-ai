import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from training.acquire_skin_evaluation import acquire


def archive_bytes(items):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        for name, value in items.items():
            archive.writestr(name, value)
    return stream.getvalue()


def setup_source(tmp_path, monkeypatch, overlap=False):
    earlier = tmp_path / 'earlier'
    earlier.mkdir()
    manifest = earlier / 'manifest.json'
    manifest.write_text(json.dumps({'complete': True, 'dataset': {'dataset': 'synthetic fixture'},
                                   'samples': [{'subject_id': 'excluded'}]}))
    identifiers = [f'00000000-0000-0000-0000-{number:012d}' for number in range(4)]
    people = ['excluded', 'person1', 'person1', 'person2']
    rows = ['image_name,user_id,set'] + [f'{name},{person},test' for name, person in zip(identifiers, people)]
    if overlap:
        rows.append('00000000-0000-0000-0000-000000000005,person2,train')
    metadata = archive_bytes({'meta.tsv': '\n'.join(rows)})
    (earlier / 'meta.zip').write_bytes(metadata)
    monkeypatch.setattr('training.acquire_skin_evaluation.META_SHA256', hashlib.sha256(metadata).hexdigest())
    image, label = io.BytesIO(), io.BytesIO()
    Image.fromarray(np.full((12, 16, 3), 100, np.uint8)).save(image, format='JPEG')
    Image.fromarray(np.full((12, 16), 2, np.uint8)).save(label, format='PNG')
    payloads = {
        'test.zip': archive_bytes({f'images/test/{name}.jpg': image.getvalue() for name in identifiers}),
        'annotations.zip': archive_bytes({f'annotations/test/{name}.png': label.getvalue() for name in identifiers})}
    class Remote(io.BytesIO):
        def __init__(self, url):
            payload = payloads[url.rsplit('/', 1)[-1]]
            super().__init__(payload)
            self.size = self.transferred_bytes = len(payload)
            self.etag = 'fixture'
    monkeypatch.setattr('training.acquire_skin_evaluation.RemoteZipReader', Remote)
    return manifest


def test_acquisition_preserves_bytes_groups_and_resume_then_rejects_tampering(tmp_path, monkeypatch):
    manifest = setup_source(tmp_path, monkeypatch)
    output = tmp_path / 'selected'
    first = acquire(manifest, output, 2)
    assert first['complete'] and len(first['samples']) == 2
    assert {row['subject_id'] for row in first['samples']} == {'person1', 'person2'}
    resumed = acquire(manifest, output, 2)
    assert first['samples'] == resumed['samples']
    assert all(row['facial_skin_pixels'] == 192 for row in first['samples'])
    corrupted = output / Path(first['samples'][0]['image'])
    corrupted.write_bytes(b'changed source')
    with pytest.raises(ValueError, match='original archive'):
        acquire(manifest, output, 2)
    assert corrupted.read_bytes() == b'changed source'


def test_acquisition_rejects_subject_overlap_before_downloading(tmp_path, monkeypatch):
    manifest = setup_source(tmp_path, monkeypatch, overlap=True)
    with pytest.raises(ValueError, match='Subject overlap'):
        acquire(manifest, tmp_path / 'selected', 2)
    assert not (tmp_path / 'selected').exists()
