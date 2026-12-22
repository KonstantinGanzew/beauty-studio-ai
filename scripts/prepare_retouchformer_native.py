import json
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.model_store import digest

root = Path(__file__).resolve().parents[1]
output = root / '.artifacts/retouchformer-native-sources-v1'
if output.exists():
    raise ValueError('Use a new fixture directory.')
output.mkdir()
fixtures = [
    ('NHQ202009150005', '.artifacts/photometric-highres/validation/source.png',
     '3ef9c6d88c1dd085b97f4f13cbca0cd81901e1a0502d568eb3d155c52dd3e29d', '.artifacts/frequency-portrait16-v1'),
    ('NHQ202009150002', '.artifacts/segmentation-fixtures/NHQ202009150002/source.png',
     'c9e2bbf1493f32fec679101ec4fddaefc30e991e8ab33bcc8999bcdc7191c7e7', '.artifacts/frequency-second-level02-v1')]
rows, sources = [], []
for identifier, source, checksum, masks in fixtures:
    path = root / source
    if digest(path) != checksum:
        raise ValueError('NASA fixture changed.')
    folder = output / identifier
    folder.mkdir()
    bounds = (2300, 800, 2812, 1312)
    with Image.open(path) as image:
        shape = image.size
        image.convert('RGB').crop(bounds).save(folder / 'target.png')
    for key, name in (('editable_mask', 'mask'), ('protected_mask', 'protected')):
        with Image.open(root / masks / (name+'.png')) as image:
            if image.size != shape:
                raise ValueError('Native mask is not aligned with the source.')
            values = np.asarray(image.convert('L').crop(bounds))
            Image.fromarray((values > 127).astype(np.uint8)*255).save(folder / (key+'.png'))
    row = {'id': identifier, 'subject_id': identifier, 'split': 'validation', 'pair_kind': 'identity',
           'target': identifier+'/target.png', 'image': identifier+'/target.png',
           'editable_mask': identifier+'/editable_mask.png', 'protected_mask': identifier+'/protected_mask.png'}
    rows.append(row)
    sources.append({'id': identifier, 'source': source, 'source_sha256': checksum, 'source_size': shape,
                    'origin_xy': bounds[:2], 'patch_size': 512, 'resized': False,
                    'source_url': 'https://images.nasa.gov/details/'+identifier,
                    'mask_sha256': digest(root / masks / 'mask.png'),
                    'protected_sha256': digest(root / masks / 'protected.png')})
metadata = {'dataset': {'id': 'NASA-native-512-engineering-v1', 'authors': 'NASA / Bill Ingalls',
                        'sources': sources, 'conditions': 'https://www.nasa.gov/nasa-brand-center/images-and-media/',
                        'purpose': 'Local engineering evaluation only; not training, advertising or expert retouch targets.',
                        'license_files': [], 'professional_targets': False}, 'samples': rows}
manifest = output / 'manifest.json'
manifest.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
plan = json.loads((root / 'data/examples/retouchformer-control-plan-v1.json').read_text(encoding='utf-8'))
plan.update({'manifest': manifest.relative_to(root).as_posix(), 'manifest_sha256': digest(manifest),
             'selection': 'Two existing NASA RGB8 sources, native 512x512 at fixed origin (2300,800), before candidate inference.',
             'samples': [{'id': row['id'], 'subject_id': row['subject_id'], 'image': row['target'],
                           'editable': row['editable_mask'], 'protected': row['protected_mask'],
                           'sha256': {key: digest(output / row[key]) for key in ('target', 'editable_mask', 'protected_mask')}} for row in rows],
             'source_fixtures': sources,
             'limitation': 'Synthetic spots on native 512-pixel fragments of two known NASA engineering portraits. Not a complete high-resolution photograph or professional retouch evaluation.'})
path = root / 'data/examples/retouchformer-native-plan-v1.json'
if path.exists():
    raise ValueError('Protocol already exists.')
path.write_text(json.dumps(plan, indent=2), encoding='utf-8')
print(json.dumps({'native_sources': len(rows), 'cases': len(rows)*3, 'plan_sha256': digest(path)}))
