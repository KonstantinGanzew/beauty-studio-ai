"""Acquire five pinned Commons eye photographs for local, partial-label research."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageCms, ImageOps

from beautystudio.model_store import ROOT, digest
from .data import local_path

CATALOG = ROOT / 'data/examples/eye-vessel-sources-v1.json'


def working_png(payload):
    with Image.open(BytesIO(payload)) as source:
        profile = source.info.get('icc_profile')
        image = ImageOps.exif_transpose(source).convert('RGB')
        if profile:
            image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(BytesIO(profile)),
                                             ImageCms.createProfile('sRGB'), outputMode='RGB')
        clean = Image.frombytes('RGB', image.size, image.tobytes())
        output = BytesIO()
        clean.save(output, format='PNG')
        return output.getvalue()


def source_bytes(record):
    request = Request(record['url'], headers={'User-Agent': 'BeautyStudioAI local research acquisition'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=40) as response:
                return response.read(record['original_bytes'] + 1)
        except HTTPError as error:
            if error.code != 429 or attempt == 2:
                raise
            delay = error.headers.get('Retry-After', '60')
            error.close()
            if not delay.isdigit() or int(delay) > 60:
                raise RuntimeError('Rate limited; retry later according to server Retry-After.') from None
            print(json.dumps({'rate_limited': record['id'], 'retry_after_seconds': int(delay)}), flush=True)
            time.sleep(max(1, int(delay)))
    raise RuntimeError('Acquisition attempts exhausted.')


def acquire(output, verify_existing=False):
    manifest = json.loads(CATALOG.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    for record in manifest['samples']:
        image_path = local_path(output.resolve(), record['image'])
        raw_path = image_path.parent / 'source.jpg'
        if verify_existing:
            if not raw_path.is_file() or not image_path.is_file():
                raise ValueError('Missing source or working image: ' + record['id'])
            payload = raw_path.read_bytes()
        else:
            payload = raw_path.read_bytes() if raw_path.exists() else source_bytes(record)
        if (len(payload) != record['original_bytes']
                or hashlib.sha256(payload).hexdigest() != record['original_sha256']):
            raise ValueError('Pinned source checksum mismatch: ' + record['id'])
        if not verify_existing:
            converted = working_png(payload)
            if hashlib.sha256(converted).hexdigest() != record['image_sha256']:
                raise ValueError('Working PNG differs from the pinned Pillow/ImageCms conversion.')
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if not raw_path.exists():
                raw_path.write_bytes(payload)
            if image_path.exists() and digest(image_path) != record['image_sha256']:
                raise ValueError('Refusing to overwrite an altered working image.')
            if not image_path.exists():
                image_path.write_bytes(converted)
        if digest(image_path) != record['image_sha256']:
            raise ValueError('Working image checksum mismatch: ' + record['id'])
        print(json.dumps({'verified_source': record['id'], 'split': record['split']}), flush=True)
        if not verify_existing:
            time.sleep(2)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists() and manifest_path.read_bytes() != CATALOG.read_bytes():
        raise ValueError('Existing manifest differs from the source catalog.')
    if not manifest_path.exists():
        manifest_path.write_bytes(CATALOG.read_bytes())
    report = {'sources': len(manifest['samples']), 'original_bytes': sum(r['original_bytes'] for r in manifest['samples']),
              'manifest_sha256': digest(CATALOG), 'photos_uploaded': False, 'model_inference_performed': False}
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/local/eye-vessel-pilot-v1')
    parser.add_argument('--verify-existing', action='store_true')
    args = parser.parse_args()
    acquire(args.output, args.verify_existing)
