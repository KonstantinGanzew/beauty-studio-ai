"""All development subjects, including RGB-selected and field-loss-selected checkpoints."""
import html
import json
import re
import shutil

from beautystudio.model_store import ROOT, digest
from training.data import local_path
from training.intrinsic_extended import OUTPUT, PLAN, checked_plan
from scripts.review_intrinsic_learning import figure


def page(title, body):
    return ('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>'+html.escape(title)+'</title><style>body{background:#17191d;color:#eee;font:16px sans-serif;margin:28px;max-width:1800px}'
            'a{color:#8ed8eb}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #444;text-align:left}'
            '.row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}figure{margin:0}figure img{width:100%}'
            '.portrait{width:96px}figcaption{text-align:center}.note{line-height:1.5;color:#c8cbd0}details{margin:16px 0 32px}</style>'
            '<h1>'+html.escape(title)+'</h1>'+body+'</html>')


def build():
    plan, parent = checked_plan()
    summary_path = ROOT/'docs/results/intrinsic-extended-v1.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    report = summary['training']
    assert report['completed'] and summary['plan_sha256'] == digest(PLAN)
    assert summary['training_report_sha256'] == digest(OUTPUT/'report.json')
    variants = {item['variant']: item for item in report['variants']}
    verifications = {item['variant']: item for item in summary['verification']}
    rows = [row for row in parent['samples'] if row['split'] == 'validation']
    groups = {}
    for row in rows:
        assert all(re.fullmatch(r'[A-Za-z0-9_-]+', row[key]) for key in ('id', 'subject_id'))
        groups.setdefault(row['subject_id'], []).append(row)
    assert len(rows) == 128 and len(groups) == 32
    output = ROOT/'.artifacts/intrinsic-extended-review-v1'
    output.mkdir(exist_ok=False)
    (output/'licenses').mkdir()
    manifest = ROOT/parent['manifest']
    assert digest(manifest) == parent['manifest_sha256']
    for item in parent['dataset']['license_files']:
        path = local_path(manifest.parent, item['path'])
        assert digest(path) == item['sha256']
        shutil.copyfile(path, output/'licenses'/path.name)
    (output/'dataset-provenance.json').write_text(json.dumps(parent['dataset'], indent=2), encoding='utf-8')
    attribution = ('<p class="note">EasyPortrait — Alexander Kapitanov, Karina Kvanchiani и участники проекта. '
                   'Кропы и искусственные изменения для локального исследования; собственная лицензия EasyPortrait. '
                   'Цель обратимости не является профессиональной ретушью. Validation уже использовалась в предыдущих опытах; test не открыт.</p>')
    headline = ['<p class="note">Все 32 проверочных участника, без отбора успешных примеров. '
                '«Выбор по RGB» учитывает сохранение исходных контролей. Шаг 0 означает исходную нулевую модель, '
                'а не полезную обученную коррекцию. «Минимум ошибки поля» показан для диагностики и может нарушать ограничения.</p>', attribution]
    headline.append('<table><tr><th>Вариант</th><th>Шаг по RGB / полю</th><th>Улучшение RGB</th><th>Изменение исходных контролей</th><th>Допуск</th></tr>')
    for name, item in variants.items():
        metrics = item['metrics']
        headline.append(f'<tr><td>{name}</td><td>{item["best_step"]} / {item["field_best_step"]}</td>'
                        f'<td>{100*metrics["correction_error_improvement"]:.2f}%</td>'
                        f'<td>{metrics["identity_mean_change_rgb8"]:.4f}; худшее {metrics["identity_worst_mean_change_rgb8"]:.4f}</td>'
                        f'<td>{"Пройден" if metrics["passed"] else "Не пройден"}</td></tr>')
    headline.append('</table><h2>Все участники</h2><table>')
    pages = []
    labels = {'rgb-control': 'RGB', 'rgb-intrinsic': 'RGB + Marigold'}
    for subject in sorted(groups):
        cases = groups[subject]
        assert len(cases) == 4 and sum(row['pair_kind'] == 'identity' for row in cases) == 1
        destination = output/subject
        destination.mkdir()
        body = ['<p><a href="../index.html">Все участники</a></p>', attribution]
        for row in cases:
            case = destination/row['id']
            case.mkdir()
            for key, filename in (('image', 'input.png'), ('target', 'target.png'),
                                  ('editable_mask', 'mask.png'), ('protected_mask', 'protected.png')):
                path = local_path(manifest.parent, row[key])
                assert digest(path) == row['files_sha256'][key]
                shutil.copyfile(path, case/filename)
            displayed = [('input.png', 'Вход')]
            body.append('<h2>'+html.escape(row['id'])+' · '+row['pair_kind']+'</h2>')
            measurements = []
            for variant, item in variants.items():
                selected = next(value for value in item['metrics']['rows'] if value['id'] == row['id'])
                field = next(value for value in verifications[variant]['field_best_cpu_metrics']['rows'] if value['id'] == row['id'])
                for suffix, source, metrics, label in (
                    ('selected', OUTPUT/variant/'validation'/(row['id']+'.png'), selected,
                     labels[variant]+' · выбор по RGB, шаг '+str(item['best_step'])),
                    ('field-best', ROOT/'.artifacts/intrinsic-extended-verification-v1'/(variant+'-field-best')/(row['id']+'.png'), field,
                     labels[variant]+' · минимум ошибки поля, шаг '+str(item['field_best_step']))):
                    assert digest(source) == metrics['result_sha256']
                    filename = variant+'-'+suffix+'.png'
                    shutil.copyfile(source, case/filename)
                    displayed.append((filename, label))
                    measurements.append(f'{html.escape(label)}: ошибка {metrics["before_mae_rgb8"]:.4f} → {metrics["after_mae_rgb8"]:.4f}')
            displayed.append(('target.png', 'Цель обратимости'))
            body.append('<div class="row">'+''.join(figure(row['id']+'/'+filename, label) for filename, label in displayed)+'</div>')
            body.append('<p>'+'; '.join(measurements)+'.</p><details><summary>Маски</summary><div class="row">'
                        +figure(row['id']+'/mask.png', 'Маска применения')+figure(row['id']+'/protected.png', 'Защищённые зоны')+'</div></details>')
        body.append('<p><a href="../licenses/EasyPortrait-en.pdf">Лицензия</a> · <a href="../dataset-provenance.json">Происхождение данных</a></p>')
        (destination/'index.html').write_text(page('Проверочный участник '+subject, ''.join(body)), encoding='utf-8')
        identity = next(row for row in cases if row['pair_kind'] == 'identity')
        headline.append(f'<tr><td><img class="portrait" src="{subject}/{identity["id"]}/input.png" alt="Исходный контроль"></td>'
                        f'<td>{subject}</td><td><a href="{subject}/index.html">Все сравнения</a></td></tr>')
        pages.append({'path': subject+'/index.html', 'images': 32, 'subject_id': subject})
    headline.append('</table><p><a href="licenses/EasyPortrait-en.pdf">Лицензия</a> · '
                    '<a href="dataset-provenance.json">Происхождение данных</a> · <a href="report.json">Отчёт</a></p>')
    (output/'index.html').write_text(page('Dodge & Burn: длительное обучение и выбор весов', ''.join(headline)), encoding='utf-8')
    result = {'protocol': plan['protocol'], 'plan_sha256': digest(PLAN), 'summary_sha256': digest(summary_path),
              'pages': pages, 'index_images': 32, 'validation_images': 128, 'professional_targets': False,
              'test_images_included': False, 'code_sha256': digest(ROOT/'scripts/review_intrinsic_extended.py')}
    (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'pages': 33, 'images': 1056}), flush=True)


if __name__ == '__main__':
    build()
