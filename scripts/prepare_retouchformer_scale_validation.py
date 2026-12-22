"""Freeze a new-placement check before further inference; retain the same two identities."""
import json

from beautystudio.model_store import ROOT, digest


def prepare():
    original = ROOT / 'data/examples/retouchformer-face-scale-plan-v1.json'
    destination = ROOT / 'data/examples/retouchformer-face-scale-plan-v2.json'
    fusion_destination = ROOT / 'data/examples/retouchformer-fusion-plan-v3.json'
    if destination.exists() or fusion_destination.exists():
        raise ValueError('Validation plans already exist; do not overwrite frozen choices.')
    plan = json.loads(original.read_text(encoding='utf-8'))
    plan['seed'] = 142
    plan['derived_from'] = {'path': original.relative_to(ROOT).as_posix(), 'sha256': digest(original)}
    plan['role'] = 'New artificial placement seed on the same two photographs. Not independent subjects; identity controls are repeated, not new evidence.'
    plan['selection'] = 'All original face crops, both spot types and both sizes. New seed fixed before any new-placement inference.'
    destination.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    fusion = json.loads((ROOT / 'data/examples/retouchformer-fusion-plan-v2.json').read_text(encoding='utf-8'))
    fusion.update({'phase': plan['role'], 'source_study': '.artifacts/retouchformer-face-scale-v2',
                   'source_plan': destination.relative_to(ROOT).as_posix(),
                   'gate_requirement': 'Retain the original component/mean gain checks and additionally require that neither size group has lower mean gain than native tiles. Evaluate once, without changing fusion parameters.',
                   'require_each_size_group_nonregression': True,
                   'selection_source_report': '.artifacts/retouchformer-fusion-v2/report.json',
                   'selection_source_report_sha256': digest(ROOT / '.artifacts/retouchformer-fusion-v2/report.json')})
    fusion_destination.write_text(json.dumps(fusion, indent=2), encoding='utf-8')
    print(json.dumps({'face_plan_sha256': digest(destination), 'fusion_plan_sha256': digest(fusion_destination),
                      'new_seed': 142, 'new_independent_portraits': 0}))


if __name__ == '__main__':
    prepare()
