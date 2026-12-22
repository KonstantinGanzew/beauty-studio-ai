"""Local comparison of every evaluated subject, with explicit target limitations."""
import json
import re
import shutil

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_pixelmaster import OUTPUT, PLAN, checked_plan
from scripts.review_intrinsic_extended import page
from scripts.review_intrinsic_learning import figure
from training.data import local_path

DIRECTORY = ROOT / ".artifacts/pixelmaster-review-v2"


def build():
    plan = checked_plan()
    summary_path = ROOT / "docs/results/pixelmaster-evaluation-v1.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["completed"] and summary["plan_sha256"] == digest(PLAN)
    assert summary["evaluation_report_sha256"] == digest(OUTPUT / "report.json")
    DIRECTORY.mkdir(exist_ok=False)
    (DIRECTORY / "licenses").mkdir()
    dataset = plan["datasets"]["dodge-burn"]
    base = (ROOT / dataset["manifest"]).parent
    for item in dataset["dataset"]["license_files"]:
        source = local_path(base, item["path"])
        assert digest(source) == item["sha256"]
        shutil.copyfile(source, DIRECTORY / "licenses" / source.name)
    (DIRECTORY / "dataset-provenance.json").write_text(json.dumps(dataset["dataset"], indent=2), encoding="utf-8")
    attribution = ('<p class="note">EasyPortrait — Alexander Kapitanov, Karina Kvanchiani и участники. '
                   'Собственная лицензия EasyPortrait; кропы и искусственные изменения для локального исследования. '
                   'PixelMaster — chocotan, опубликованные веса GPL-3.0-or-later; происхождение целей раскрыто не полностью. '
                   'Профессиональное качество не подтверждено. Все 32 проверочных участника; test не открыт.</p>')
    index = [attribution, '<p>Модели тона кожи и светотени не прошли контроль обратимости. '
             'Для Heal и Mattifier здесь нет экспертных целей; их изменения нельзя автоматически назвать исправлениями или ошибками.</p>',
             '<table><tr><th>Модель</th><th>Ошибка до → после</th><th>Изменение исходных контролей</th><th>Результат</th></tr>']
    experiments = {item["model"]: item for item in summary["experiments"]}
    for name in ("neutral_gray", "face_skin_unify"):
        metrics = experiments[name]["summary"]
        index.append(f'<tr><td>{name}</td><td>{metrics["correction_mean_before_rgb8"]:.4f} → {metrics["correction_mean_after_rgb8"]:.4f}</td>'
                     f'<td>{metrics["identity_mean_change_rgb8"]:.4f}</td><td>Не пройден</td></tr>')
    index.append('</table><h2>Все участники</h2><table>')
    subjects = sorted({row["subject_id"] for row in dataset["samples"]})
    pages = []
    for subject in subjects:
        assert re.fullmatch(r"[A-Za-z0-9_-]+", subject)
        folder = DIRECTORY / subject
        folder.mkdir()
        body = ['<p><a href="../index.html">Все участники</a></p>', attribution]
        identity = None
        for name, title in (("neutral_gray", "Светотень"), ("face_skin_unify", "Тон кожи")):
            experiment = experiments[name]
            data = plan["datasets"][experiment["dataset"]]
            source_root = (ROOT / data["manifest"]).parent
            rows = [row for row in data["samples"] if row["subject_id"] == subject]
            assert len(rows) == 4
            body.append('<h2>' + title + '</h2>')
            for row in rows:
                case = folder / name / row["id"]
                case.mkdir(parents=True)
                for key, filename in (("image", "input.png"), ("target", "target.png")):
                    source = local_path(source_root, row[key])
                    assert digest(source) == row["files_sha256"][key]
                    shutil.copyfile(source, case / filename)
                source = OUTPUT / name / (row["id"] + ".png")
                record = next(value for value in experiment["rows"] if value["id"] == row["id"])
                assert digest(source) == record["result_sha256"]
                shutil.copyfile(source, case / "result.png")
                prefix = name + '/' + row["id"] + '/'
                body.append('<h3>' + row["pair_kind"] + '</h3><div class="row">'
                            + figure(prefix + 'input.png', 'Вход') + figure(prefix + 'result.png', 'Результат с защитой')
                            + figure(prefix + 'target.png', 'Цель обратимости — не Beauty-эталон') + '</div>'
                            + f'<p>Ошибка внутри кожи: {record["before_mae_rgb8"]:.4f} → {record["after_mae_rgb8"]:.4f} RGB8.</p>')
                if name == "neutral_gray" and row["pair_kind"] == "identity":
                    identity = row
        assert identity is not None
        for key, filename in (("image", "original.png"), ("editable_mask", "editable.png"), ("protected_mask", "protected.png")):
            shutil.copyfile(local_path(base, identity[key]), folder / filename)
        body.append('<h2>Без экспертного эталона</h2><div class="row">' + figure('original.png', 'Исходный портрет'))
        for name, label in (("qyg", "Mattifier · qyg"), ("blemish", "Heal · blemish")):
            source = OUTPUT / name / (identity["id"] + ".png")
            record = next(row for row in experiments[name]["rows"] if row["id"] == identity["id"])
            assert digest(source) == record["result_sha256"]
            shutil.copyfile(source, folder / (name + ".png"))
            body.append(figure(name + '.png', label))
        body.append('</div><details><summary>Маски применения и защиты</summary><div class="row">'
                    + figure('editable.png', 'Применение') + figure('protected.png', 'Защита') + '</div></details>'
                    '<p><a href="../licenses/EasyPortrait-en.pdf">Лицензия данных</a> · '
                    '<a href="../dataset-provenance.json">Происхождение данных</a></p>')
        (folder / "index.html").write_text(page('PixelMaster · участник ' + subject, ''.join(body)), encoding="utf-8")
        index.append(f'<tr><td><img class="portrait" src="{subject}/original.png" alt="Исходный портрет"></td>'
                     f'<td>{subject}</td><td><a href="{subject}/index.html">Все сравнения</a></td></tr>')
        pages.append({"path": subject + "/index.html", "images": 29})
    index.append('</table><p><a href="licenses/EasyPortrait-en.pdf">Лицензия данных</a> · '
                 '<a href="dataset-provenance.json">Происхождение данных</a> · <a href="report.json">Отчёт</a></p>')
    (DIRECTORY / "index.html").write_text(page('PixelMaster: независимая проверка четырёх моделей', ''.join(index)), encoding="utf-8")
    report = {"plan_sha256": digest(PLAN), "summary_sha256": digest(summary_path), "pages": pages,
              "index_images": 32, "total_images": 960, "production_enabled": False,
              "code_sha256": digest(ROOT / "scripts/review_pixelmaster.py")}
    (DIRECTORY / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"pages": 33, "images": 960}))


if __name__ == "__main__":
    build()
