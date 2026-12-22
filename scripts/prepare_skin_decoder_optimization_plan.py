"""Freeze an extended optimization run after the first decoder run remained underfit."""
import json

from beautystudio.model_store import ROOT, digest


def prepare():
    source = ROOT/'data/examples/scin-spatial-decoder-plan-v1.json'
    report_path = ROOT/'runs/scin-spatial-decoder-v1/report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report['plan_sha256'] != digest(source) or report['history'][-1]['step'] != 400:
        raise ValueError('Expected the completed first decoder experiment.')
    plan = json.loads(source.read_text(encoding='utf-8'))
    plan.update(learning_rate=.001, steps=2000, evaluate_every=100,
                previous_plan_sha256=digest(source), previous_report_sha256=digest(report_path),
                purpose='Optimization extension after train recall 28.69% and still-decreasing loss at step 400. Restart from the same published weights; only LR, training duration and evaluation interval change. Reused development validation, not an independent experiment.')
    target = ROOT/'data/examples/scin-spatial-decoder-plan-v2.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(target), 'learning_rate': plan['learning_rate'], 'steps': plan['steps']}))


if __name__ == '__main__':
    prepare()
