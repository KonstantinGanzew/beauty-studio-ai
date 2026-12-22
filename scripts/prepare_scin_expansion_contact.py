"""Inspect only the remaining pre-existing SCIN training cases, never reserved test."""
import json

from PIL import Image, ImageDraw

from beautystudio.model_store import ROOT, digest
from training.annotation import case_split


def prepare():
    original = ROOT/'data/local/scin-acne-annotation-v1/workspace.json'
    old_selection = json.loads((ROOT/'data/examples/scin-partial-selection-v1.json').read_text(encoding='utf-8'))
    if digest(original) != old_selection['source_workspace_sha256']:
        raise ValueError('Original source workspace changed.')
    manifest = json.loads(original.read_text(encoding='utf-8'))
    used = {r['id'] for r in old_selection['samples']}
    selected = [r for r in manifest['samples'] if case_split(r['case_id']) == 'train' and r['id'] not in used]
    if len(selected) != 11:
        raise ValueError('Expected eleven remaining source training cases.')
    output = ROOT/'.artifacts/scin-expansion-contact-v1'
    output.mkdir(parents=True, exist_ok=False)
    canvas = Image.new('RGB', (1320, 1200), '#191b22')
    draw = ImageDraw.Draw(canvas)
    rows = []
    for index, row in enumerate(selected):
        path = original.parent/row['image']
        if digest(path) != row['image_sha256']:
            raise ValueError('Source image checksum changed.')
        with Image.open(path) as image:
            thumb = image.convert('RGB')
            thumb.thumbnail((320, 365))
        left, top = (index % 4)*330, (index//4)*400
        canvas.paste(thumb, (left+(330-thumb.width)//2, top+30))
        draw.text((left+8, top+8), row['id']+' / train', fill='white')
        rows.append({'id': row['id'], 'case_id': row['case_id'], 'split': 'train',
                     'image': path.relative_to(ROOT).as_posix(), 'image_sha256': digest(path),
                     'width': row['width'], 'height': row['height']})
    canvas.save(output/'contact.png')
    result = {'protocol': 'scin-remaining-training-cases-v1',
              'source_workspace_sha256': digest(original), 'samples': rows,
              'selection': 'All eleven previously unselected cases in the fixed training partition. Selected before new detector inference.',
              'reserved_test_pixels_read': False, 'expert_verified': False, 'production_enabled': False}
    plan = ROOT/'data/examples/scin-expansion-selection-v1.json'
    with plan.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'selected_training_cases': len(rows), 'selection_sha256': digest(plan)}))


if __name__ == '__main__':
    prepare()
