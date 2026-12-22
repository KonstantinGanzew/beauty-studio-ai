"""Select existing SCIN cases before partial annotation, never loading reserved test pixels."""
import json

from PIL import Image, ImageDraw

from beautystudio.model_store import ROOT, digest
from training.annotation import case_split


def prepare():
    workspace = ROOT / 'data/local/scin-acne-annotation-v1/workspace.json'
    plan_path = ROOT / 'data/examples/scin-partial-selection-v1.json'
    output = ROOT / '.artifacts/scin-partial-selection-v1'
    if plan_path.exists() or output.exists():
        raise ValueError('Selection already exists; preserve the frozen choice.')
    data = json.loads(workspace.read_text(encoding='utf-8'))
    training = [row for row in data['samples'] if case_split(row['case_id']) == 'train'][:6]
    validation = [row for row in data['samples'] if case_split(row['case_id']) == 'validation']
    selected = training+validation
    output.mkdir()
    sheet = Image.new('RGB', (3*340, 3*400), '#181a20')
    draw = ImageDraw.Draw(sheet)
    rows = []
    for index, row in enumerate(selected):
        path = workspace.parent / row['image']
        if digest(path) != row['image_sha256']:
            raise ValueError('Selected SCIN source changed.')
        with Image.open(path) as image:
            image = image.convert('RGB')
            image.thumbnail((330, 365))
            x, y = index % 3*340, index//3*400
            sheet.paste(image, (x, y+28))
            draw.text((x+4, y+7), row['id']+' / '+case_split(row['case_id']), fill='white')
        rows.append({'id': row['id'], 'case_id': row['case_id'], 'split': case_split(row['case_id']),
                     'image': path.relative_to(ROOT).as_posix(), 'image_sha256': row['image_sha256'],
                     'width': row['width'], 'height': row['height']})
    sheet.save(output / 'contact.png')
    plan = {'protocol': 'scin-partial-skin-candidate-v1', 'created_on': '2026-12-22',
            'source_workspace': workspace.relative_to(ROOT).as_posix(), 'source_workspace_sha256': digest(workspace),
            'license_file': 'licenses/SCIN.txt', 'license_sha256': digest(ROOT / 'licenses/SCIN.txt'),
            'dataset': data['dataset'], 'samples': rows,
            'selection': 'First six train cases and all three validation cases under the existing deterministic case-only split, before model output inspection.',
            'reserved_test_cases_not_loaded': [row['id'] for row in data['samples'] if case_split(row['case_id']) == 'test'],
            'annotation_policy': {'candidate': 1, 'retain': 0, 'unknown': 255,
                                  'expert_verified': False, 'initial_status': 'assistant-draft',
                                  'meaning': 'Non-expert cosmetic action proposals, not diagnoses or complete lesion boundaries. Unknown pixels must be ignored by the training loss.'},
            'grouping_limitation': 'SCIN cases are not verified unique people. No identity matching or relinking is attempted. This pilot cannot establish subject-independent performance.',
            'production_enabled': False}
    plan_path.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps({'plan_sha256': digest(plan_path), 'train_cases': len(training),
                      'validation_cases': len(validation), 'test_cases_loaded': 0}))


if __name__ == '__main__':
    prepare()
