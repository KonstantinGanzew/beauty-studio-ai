"""Sparse skin action labels: candidate=1, retained=0, unknown=255, never implicit GT."""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.model_store import digest
from .annotation import AnnotationStore, decode_runs
from .data import local_path, read_rgb
from .vessel_workspace import encode_runs

TASK = 'partial-skin-defects'


def seed_labels(row, size):
    labels = np.full((size, size), 255, np.uint8)
    yy, xx = np.ogrid[:size, :size]

    def paint(selected, value):
        if np.any((labels[selected] != 255) & (labels[selected] != value)):
            raise ValueError('Conflicting candidate and retained annotations.')
        labels[selected] = value

    for key, value in (('candidate_circles', 1), ('retain_circles', 0)):
        for circle in row[key]:
            if len(circle) != 3 or any(type(v) is not int for v in circle):
                raise ValueError('Integer circle coordinates required.')
            x, y, radius = circle
            if radius < 0 or not (radius <= x < size-radius and radius <= y < size-radius):
                raise ValueError('Circle extends outside native image.')
            paint((xx-x)**2 + (yy-y)**2 <= radius**2, value)
    for rectangle in row['retain_rectangles']:
        if len(rectangle) != 4 or any(type(v) is not int for v in rectangle):
            raise ValueError('Integer rectangle coordinates required.')
        left, top, right, bottom = rectangle
        if not (0 <= left < right <= size and 0 <= top < bottom <= size):
            raise ValueError('Retained rectangle extends outside native image.')
        paint((xx >= left) & (xx < right) & (yy >= top) & (yy < bottom), 0)
    return labels


def validate_groups(rows):
    ids, cases, images = set(), {}, {}
    for row in rows:
        if row['split'] not in ('train', 'validation'):
            raise ValueError('Only train and validation are allowed; no reserved test access.')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', row['id']) or row['id'] in ids:
            raise ValueError('Invalid or duplicate crop ID.')
        ids.add(row['id'])
        for table, key in ((cases, row['case_id']), (images, row['image_sha256'])):
            if key in table and table[key] != row['split']:
                raise ValueError('Case or image leakage across splits.')
            table[key] = row['split']
    if set(cases.values()) != {'train', 'validation'}:
        raise ValueError('Both fixed source splits are required.')


def prepare(source, seed, output):
    manifest = json.loads(source.read_text(encoding='utf-8'))
    marks = json.loads(seed.read_text(encoding='utf-8'))
    if (manifest.get('kind') != 'partial-skin-source-pilot'
            or marks.get('kind') != 'partial-skin-seed'
            or marks.get('expert_verified') is not False
            or marks.get('status') != 'assistant-draft'
            or digest(source) != marks['source_manifest_sha256']):
        raise ValueError('Invalid or changed source/assistant seed provenance.')
    validate_groups(manifest['samples'])  # Before opening any image.
    seeds = {row['id']: row for row in marks['samples']}
    if len(seeds) != len(marks['samples']) or set(seeds) != {r['id'] for r in manifest['samples']}:
        raise ValueError('Seed IDs must match the frozen source manifest.')
    license_path = local_path(source.parent, manifest['license_file'])
    if digest(license_path) != manifest['license_sha256']:
        raise ValueError('Source license checksum changed.')
    prepared = []
    for row in manifest['samples']:
        image_path = local_path(source.parent, row['image'])
        if digest(image_path) != row['image_sha256']:
            raise ValueError('Source crop checksum changed.')
        rgb = read_rgb(image_path)
        if rgb.shape != (row['size'], row['size'], 3):
            raise ValueError('Native crop dimensions changed.')
        prepared.append((row, image_path, seed_labels(seeds[row['id']], row['size'])))
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, output / 'source-manifest.json')
    shutil.copyfile(seed, output / 'seed-annotations.json')
    shutil.copyfile(license_path, output / 'SCIN.txt')
    rows = []
    for row, image_path, labels in prepared:
        shutil.copyfile(image_path, output / (row['id']+'.png'))
        rows.append({'id': row['id'], 'image': row['id']+'.png', 'image_sha256': row['image_sha256'],
                     'width': row['size'], 'height': row['size'], 'source_metadata': row,
                     'attribution': {'author': 'Google SCIN contributors', 'license': 'SCIN Data Use License'}})
    path = output / 'workspace.json'
    body = {'format_version': 1, 'kind': 'annotation-workspace', 'task': TASK,
            'dataset': manifest['dataset'], 'samples': rows,
            'source_manifest_sha256': digest(source), 'seed_annotation_sha256': digest(seed),
            'expert_verified': False, 'test_pixels_read_in_this_pilot': False}
    path.write_text(json.dumps(body, indent=2), encoding='utf-8')
    store = AnnotationStore(path)
    for row, _, labels in prepared:
        state = store.get(row['id'])
        editor = np.where(labels == 255, 0, np.where(labels == 1, 1, 2)).astype(np.uint8)
        state.update(runs=encode_runs(editor), note='Assistant draft. '+seeds[row['id']]['note'])
        store.save(row['id'], state)
    return path


def export(workspace, output, include_drafts=False):
    store = AnnotationStore(workspace)
    if store.manifest.get('task') != TASK:
        raise ValueError('Expected partial skin workspace.')
    source = local_path(store.root, 'source-manifest.json')
    seed = local_path(store.root, 'seed-annotations.json')
    if (digest(source) != store.manifest['source_manifest_sha256']
            or digest(seed) != store.manifest['seed_annotation_sha256']):
        raise ValueError('Frozen provenance changed.')
    original = json.loads(source.read_text(encoding='utf-8'))
    originals = {row['id']: row for row in original['samples']}
    selected = []
    for identifier, sample in store.rows.items():
        if sample['source_metadata'] != originals[identifier]:
            raise ValueError('Source metadata changed, including split or case.')
        state = store.get(identifier)
        if state['status'] == 'rejected' or (state['status'] != 'reviewed' and not include_drafts):
            continue
        if state['status'] == 'reviewed' and (not state['complete'] or not state['reviewer'].strip()):
            raise ValueError('Incomplete operator review record.')
        editor = decode_runs(state['runs'], state['width'], state['height'])
        labels = np.where(editor == 0, 255, np.where(editor == 1, 1, 0)).astype(np.uint8)
        selected.append((sample, state, labels))
    if not selected:
        raise ValueError('No reviewed crops. Draft export requires explicit --include-drafts.')
    validate_groups([r[0]['source_metadata'] for r in selected])
    license_path = local_path(store.root, 'SCIN.txt')
    if digest(license_path) != original['license_sha256']:
        raise ValueError('Source license checksum changed.')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(license_path, output / 'SCIN.txt')
    rows = []
    for sample, state, labels in selected:
        identifier = sample['id']
        image_path, label_path = output / (identifier+'.png'), output / (identifier+'-labels.png')
        shutil.copyfile(store.image_path(identifier), image_path)
        Image.fromarray(labels).save(label_path)
        rows.append({**sample['source_metadata'], 'image': image_path.name,
                     'labels': label_path.name, 'labels_sha256': digest(label_path),
                     'annotation': {'status': state['status'], 'revision': state['revision'],
                                    'reviewer': state['reviewer'], 'complete': state['complete']}})
    result = {'format_version': 1, 'kind': 'partial-skin-training', 'samples': rows,
              'dataset': original['dataset'], 'candidate_label': 1, 'retained_label': 0,
              'unknown_label': 255, 'expert_verified': False, 'production_enabled': False,
              'workspace_sha256': digest(workspace), 'seed_sha256': digest(seed),
              'source_manifest_sha256': digest(source), 'include_drafts': bool(include_drafts),
              'license_file': 'SCIN.txt', 'license_sha256': digest(output / 'SCIN.txt')}
    destination = output / 'manifest.json'
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    return destination


def load(manifest_path, *, allow_drafts=False):
    body = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (body.get('kind') != 'partial-skin-training' or body.get('format_version') != 1
            or [body.get(key) for key in ('candidate_label', 'retained_label', 'unknown_label')] != [1, 0, 255]):
        raise ValueError('Expected explicit partial skin label semantics.')
    validate_groups(body['samples'])  # Reject reserved test before image access.
    if digest(local_path(manifest_path.parent, body['license_file'])) != body['license_sha256']:
        raise ValueError('Dataset license changed.')
    samples = []
    for row in body['samples']:
        review = row['annotation']
        if review['status'] not in ('draft', 'reviewed'):
            raise ValueError('Rejected or unknown annotation status.')
        if review['status'] == 'draft' and not allow_drafts:
            raise ValueError('Draft labels require explicit --allow-drafts research mode.')
        if review['status'] == 'reviewed' and (not review['complete'] or not review['reviewer'].strip()):
            raise ValueError('Incomplete operator review record.')
        image_path = local_path(manifest_path.parent, row['image'])
        labels_path = local_path(manifest_path.parent, row['labels'])
        if digest(image_path) != row['image_sha256'] or digest(labels_path) != row['labels_sha256']:
            raise ValueError('Training image or label checksum changed.')
        rgb = read_rgb(image_path)
        with Image.open(labels_path) as image:
            labels = np.array(image)
        if (labels.dtype != np.uint8 or labels.shape != rgb.shape[:2]
                or not np.isin(labels, [0, 1, 255]).all() or not (labels != 255).any()):
            raise ValueError('Invalid or empty partial pixel labels.')
        if rgb.shape[:2] != (row['size'], row['size']) or row['size'] % 64:
            raise ValueError('Native detector crops must be square multiples of 64.')
        samples.append((row, rgb, labels))
    return body, samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--source', type=Path, required=True)
    prep.add_argument('--seed', type=Path, required=True)
    exp = commands.add_parser('export')
    exp.add_argument('--workspace', type=Path, required=True)
    exp.add_argument('--include-drafts', action='store_true')
    for command in (prep, exp):
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = (prepare(args.source, args.seed, args.output) if args.command == 'prepare'
              else export(args.workspace, args.output, args.include_drafts))
    print(json.dumps({'manifest': str(result), 'sha256': digest(result), 'expert_verified': False}))
