"""Merge eleven additional drafts without changing any existing train/validation mark."""
import json

from beautystudio.model_store import ROOT, digest
from training.partial_skin import prepare


def build():
    original_path = ROOT/'data/examples/scin-partial-labels-v1.json'
    expansion_path = ROOT/'data/examples/scin-expansion-labels-v1.json'
    source_path = ROOT/'data/local/scin-partial-skin-v2/manifest.json'
    original = json.loads(original_path.read_text(encoding='utf-8'))
    expansion = json.loads(expansion_path.read_text(encoding='utf-8'))
    if digest(source_path) != expansion['source_manifest_sha256']:
        raise ValueError('Expanded source manifest changed.')
    prior = {r['id'] for r in original['samples']}
    if any(r['id'] in prior for r in expansion['samples']):
        raise ValueError('Expansion cannot replace an existing annotation.')
    merged = {**original, 'source_manifest_sha256': digest(source_path),
              'samples': original['samples']+expansion['samples'],
              'previous_seed_sha256': digest(original_path), 'expansion_seed_sha256': digest(expansion_path),
              'previous_annotations_unchanged': True}
    seed_path = ROOT/'data/examples/scin-partial-labels-v2.json'
    with seed_path.open('x', encoding='utf-8') as stream:
        json.dump(merged, stream, indent=2)
    result = prepare(source_path, seed_path, ROOT/'data/local/scin-partial-review-v2')
    print(json.dumps({'workspace': str(result), 'sha256': digest(result), 'expert_verified': False}))


if __name__ == '__main__':
    build()
