"""Freeze a data-only expansion comparison; leave optimizer and thresholds unchanged."""
import json

import numpy as np

from beautystudio.model_store import ROOT, digest
from training.partial_skin import load


def prepare():
    original_plan = ROOT/'data/examples/scin-linear-convergence-plan-v1.json'
    plan = json.loads(original_plan.read_text(encoding='utf-8'))
    previous_path = ROOT/plan['manifest']
    expanded_path = ROOT/'data/local/scin-partial-training-v2/manifest.json'
    _, previous = load(previous_path, allow_drafts=True)
    _, expanded = load(expanded_path, allow_drafts=True)
    indexed = {row['id']: (row, rgb, labels) for row, rgb, labels in expanded}
    for row, rgb, labels in previous:
        new_row, new_rgb, new_labels = indexed[row['id']]
        if (row['split'] != new_row['split'] or row['case_id'] != new_row['case_id']
                or not np.array_equal(rgb, new_rgb) or not np.array_equal(labels, new_labels)):
            raise ValueError('Previous source pixels, labels or grouping changed.')
    old_ids = {row['id'] for row, _, _ in previous}
    if any(row['split'] != 'train' for row, _, _ in expanded if row['id'] not in old_ids):
        raise ValueError('Expansion may add training cases only.')
    plan.update(manifest=expanded_path.relative_to(ROOT).as_posix(), manifest_sha256=digest(expanded_path),
                purpose='Data-only comparison on seventeen train cases and the same three development-validation crops. All previous images and labels unchanged; identical optimizer and gates.',
                previous_plan_sha256=digest(original_plan), previous_manifest_sha256=digest(previous_path),
                previous_images_and_labels_unchanged=True)
    path = ROOT/'data/examples/scin-linear-expanded-plan-v1.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(path), 'previous_crops_and_masks_unchanged': len(previous),
                      'expanded_crops': len(expanded)}))


if __name__ == '__main__':
    prepare()
