"""Pin public Marigold Lighting metadata and fp16 safetensors, without downloading photos."""
import json
from urllib.request import Request, urlopen

from beautystudio.model_store import ROOT, digest

MODEL = 'prs-eth/marigold-iid-lighting-v1-1'
REVISION = '08c3930bb641abf786ba44ce92547507ebefbc16'
CODE_REVISION = '2bfbdeae5d10a50b71f1ba20c865d46e480f6010'


def get(url):
    with urlopen(Request(url, headers={'User-Agent': 'BeautyStudioAI-local-research'}), timeout=60) as response:
        return response.read()


def prepare():
    output = ROOT/'.artifacts/marigold-audit-v1'
    output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads(get(f'https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true'))
    if metadata['sha'] != REVISION or metadata.get('gated'):
        raise ValueError('Unexpected public model revision or access requirements.')
    assets = []
    for row in metadata['siblings']:
        name = row['rfilename']
        if name in ('.gitattributes', 'gitattributes') or name.endswith('.bin'):
            continue
        if name.endswith('.safetensors') and '.fp16.' not in name:
            continue
        url = f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true'
        if name.endswith('.safetensors'):
            assets.append({'path': name, 'url': url, 'bytes': row['size'], 'sha256': row['lfs']['sha256'], 'kind': 'weights'})
        else:
            path = output/'model'/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(get(url))
            if path.stat().st_size != row['size']:
                raise ValueError('Model metadata length changed.')
            assets.append({'path': name, 'url': url, 'bytes': path.stat().st_size, 'sha256': digest(path), 'kind': 'metadata'})
    references = []
    for name in ('LICENSE-MODEL.txt', 'LICENSE.txt', 'README.md', 'requirements.txt'):
        url = f'https://raw.githubusercontent.com/prs-eth/Marigold/{CODE_REVISION}/{name}'
        path = output/'reference'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(url))
        references.append({'path': name, 'url': url, 'bytes': path.stat().st_size, 'sha256': digest(path)})
    (output/'hf-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    catalog = {'protocol': 'marigold-iid-lighting-audit-v1', 'model': MODEL, 'revision': REVISION,
               'reference_code_revision': CODE_REVISION, 'assets': assets, 'references': references,
               'model_license': 'CreativeML Open RAIL++-M', 'reference_code_license': 'Apache-2.0',
               'variant': 'fp16 safetensors; CPU computation may cast these same weights to float32',
               'training_images_downloaded': False, 'production_enabled': False}
    destination = ROOT/'data/examples/marigold-iid-assets-v1.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(catalog, stream, indent=2)
    print(json.dumps({'catalog_sha256': digest(destination), 'model_files': len(assets),
                      'weight_bytes': sum(row['bytes'] for row in assets if row['kind'] == 'weights')}))


if __name__ == '__main__':
    prepare()
