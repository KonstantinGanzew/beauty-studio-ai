"""Acquire a new, unstratified test subset, excluding every subject in the earlier evaluation."""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import zlib
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from .acquire_easyportrait import BASE, META_SHA256, write_manifest
from .remote_zip import RemoteZipReader


def acquire(exclude_manifest, output, count=128):
    if not 1 <= count <= 256:
        raise ValueError('Count must be between 1 and 256.')
    raw_excluded = exclude_manifest.read_bytes()
    excluded = json.loads(raw_excluded)
    if not excluded['complete']:
        raise ValueError('Complete the earlier evaluation subset first.')
    subjects = {row['subject_id'] for row in excluded['samples']}
    metadata = exclude_manifest.parent / 'meta.zip'
    if digest(metadata) != META_SHA256:
        raise ValueError('Unexpected official metadata.')
    with ZipFile(metadata) as archive:
        all_rows = list(csv.DictReader(io.StringIO(archive.read('meta.tsv').decode('utf-8-sig'))))
    groups = defaultdict(set)
    for row in all_rows:
        if not re.fullmatch(r'[a-f0-9-]{36}', row['image_name']) or row['set'] not in ('train', 'val', 'test'):
            raise ValueError('Invalid metadata row.')
        groups[row['user_id']].add(row['set'])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError('Subject overlap in official splits.')
    attribution = {**excluded['dataset'], 'purpose': 'Facial-skin segmentation test only; no training.',
                   'changes': 'Unstratified subject-disjoint test subset; original image and annotation bytes unchanged.'}
    protocol = {'name': 'facial-skin-evaluation-v1', 'count': count, 'split': 'test',
                'order': 'SHA256 of beauty-face-skin-eval-v1: + UUID; first frame per eligible subject',
                'excluded_manifest_sha256': hashlib.sha256(raw_excluded).hexdigest(),
                'excluded_subjects': len(subjects), 'groups_checked_across_full_metadata': len(groups),
                'no_selection_by_skin_or_teeth_area': True}
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'manifest.json'
    if checkpoint.exists() and json.loads(checkpoint.read_text())['protocol'] != protocol:
        raise ValueError('Use a new folder for a different protocol.')
    manifest = {'format_version': 1, 'dataset': attribution, 'metadata_sha256': META_SHA256,
                'protocol': protocol, 'samples': [], 'archives': {}, 'complete': False}
    (output / 'ATTRIBUTION.json').write_text(json.dumps(attribution, indent=2))
    for language in ('en', 'ru'):
        shutil.copyfile(ROOT / f'licenses/EasyPortrait-{language}.pdf', output / f'EasyPortrait-{language}.pdf')
    shutil.copyfile(metadata, output / 'meta.zip')
    candidates = sorted((row for row in all_rows if row['set'] == 'test' and row['user_id'] not in subjects),
                        key=lambda row: hashlib.sha256(('beauty-face-skin-eval-v1:' + row['image_name']).encode()).hexdigest())
    with RemoteZipReader(BASE + 'annotations.zip') as rm, ZipFile(rm) as masks, \
            RemoteZipReader(BASE + 'test.zip') as ri, ZipFile(ri) as images:
        for row in candidates:
            if len(manifest['samples']) == count:
                break
            if row['user_id'] in subjects:
                continue
            name = row['image_name']
            image_info = images.getinfo(f'images/test/{name}.jpg')
            mask_info = masks.getinfo(f'annotations/test/{name}.png')
            if image_info.file_size > 32 * 1024 * 1024 or mask_info.file_size > 32 * 1024 * 1024:
                raise ValueError('Unexpected sample size.')
            image_path, mask_path = output / f'images/test/{name}.jpg', output / f'annotations/test/{name}.png'
            for archive, info, path in ((images, image_info, image_path), (masks, mask_info, mask_path)):
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    temporary = path.with_suffix('.part')
                    temporary.write_bytes(archive.read(info))
                    temporary.replace(path)
                data = path.read_bytes()
                if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                    raise ValueError('Sample differs from the original archive member.')
            with Image.open(image_path) as image, Image.open(mask_path) as label_image:
                label = np.array(label_image)
                if (image.mode != 'RGB' or image.size != label_image.size or image.getexif().get(274, 1) != 1
                        or label.ndim != 2 or label.dtype != np.uint8 or label.max() > 8):
                    raise ValueError('Invalid image/annotation contract.')
                width, height = image.size
            subjects.add(row['user_id'])
            manifest['samples'].append({'id': name, 'subject_id': row['user_id'], 'split': 'test',
                'kind': 'unstratified', 'image': image_path.relative_to(output).as_posix(),
                'annotation': mask_path.relative_to(output).as_posix(), 'width': width, 'height': height,
                'facial_skin_pixels': int(np.count_nonzero(label == 2)),
                'image_sha256': digest(image_path), 'annotation_sha256': digest(mask_path)})
            write_manifest(checkpoint, manifest)
            print(json.dumps({'downloaded': len(manifest['samples']), 'target': count}), flush=True)
        if len(manifest['samples']) != count:
            raise ValueError('Not enough independent subjects.')
        for name, remote in (('annotations.zip', rm), ('test.zip', ri)):
            manifest['archives'][name] = {'etag': remote.etag, 'bytes': remote.size,
                                          'transferred_bytes': remote.transferred_bytes}
    manifest['complete'] = True
    write_manifest(checkpoint, manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclude-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=128)
    args = parser.parse_args()
    acquire(args.exclude_manifest, args.output, args.count)
