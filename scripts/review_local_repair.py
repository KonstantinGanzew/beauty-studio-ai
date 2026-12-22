"""Local full-cohort comparison and nearest-neighbour detail crops of known missing pixels."""
import html
import json
import shutil

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_local_repair import BASELINE, OUTPUT, checked_evaluation
from training.data import local_path, read_rgb
from training.train_local_repair import DATA

DIRECTORY = ROOT / ".artifacts/native-repair-review-v1"


def page(title, body):
    return ('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>' + html.escape(title) + '</title><style>body{background:#17191d;color:#eee;font:16px sans-serif;margin:28px;max-width:1300px}'
            'a{color:#8ed8eb}.row{display:grid;grid-template-columns:repeat(4,minmax(0,256px));gap:16px;margin:12px 0}'
            '.full{display:grid;grid-template-columns:repeat(3,minmax(0,384px));gap:16px}figure{margin:0}figure img{width:100%;height:auto}'
            '.detail img{image-rendering:pixelated}figcaption{text-align:center;line-height:1.5}.portrait{width:96px}'
            'table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #444;text-align:left}'
            '.note{line-height:1.5;color:#c8cbd0}h2{margin-top:42px}</style><h1>' + html.escape(title) + '</h1>' + body + '</html>')


def figure(path, caption):
    return f'<figure><a href="{html.escape(path, quote=True)}"><img src="{html.escape(path, quote=True)}" alt="{html.escape(caption, quote=True)}"></a><figcaption>{html.escape(caption)}</figcaption></figure>'


def build():
    _, manifest = checked_evaluation()
    summary_path = ROOT / "docs/results/native-repair-v1.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["completed"] and summary["verified_compositions"] == 384
    DIRECTORY.mkdir(exist_ok=False)
    (DIRECTORY / "licenses").mkdir()
    for row in manifest["license_files"]:
        path = local_path(DATA, row["path"])
        assert digest(path) == row["sha256"]
        shutil.copyfile(path, DIRECTORY / "licenses" / path.name)
    (DIRECTORY / "dataset-provenance.json").write_text(json.dumps(manifest["dataset"], indent=2), encoding="utf-8")
    note = ('<p class="note">EasyPortrait · Alexander Kapitanov, Karina Kvanchiani и участники. Собственная публичная лицензия EasyPortrait. '
            'Локальное исследование: исходные пиксели, нативные фрагменты и искусственно скрытые участки. '
            'Это восстановление известных пикселей, не профессиональные пары ретуши. 64 фрагмента от 32 ранее использованных проверочных участников. '
            'Распознавание дефектов здесь не оценивается. Сеть не прошла ограничения сохранения мелких деталей.</p>')
    index = [note, '<table><tr><th>Радиус, px</th><th>MAE LaMa</th><th>MAE новой сети</th><th>Доля мелких деталей новой сети</th></tr>']
    for radius in (3, 6, 12):
        a, b = (summary["reports"][name]["variants"][str(radius)] for name in ("lama", "learned"))
        index.append(f'<tr><td>{radius}</td><td>{a["missing_mae_rgb8"]:.3f}</td><td>{b["missing_mae_rgb8"]:.3f}</td><td>{b["gradient_energy_ratio"]:.3f}</td></tr>')
    index.append('</table><p>Доля мелких деталей — отношение среднего модуля соседних перепадов внутри маски к исходнику. '
                 'Это численный индикатор сглаживания, не оценка естественности пор. При сравнении важны и цвет, и текстура.</p><table>')
    pages = []
    for row in manifest["samples"]:
        if row["split"] != "val":
            continue
        folder = DIRECTORY / row["id"]
        folder.mkdir()
        source = read_rgb(local_path(DATA, row["target"]))
        Image.fromarray(source).save(folder / "original.png")
        body = ['<p><a href="../index.html">Все фрагменты</a></p>', note,
                '<div class="row">' + figure('original.png', 'Исходный эталон · нативные 512×512') + '</div>']
        for case in row["cases"]:
            radius = case["radius"]
            mask = np.asarray(Image.open(local_path(DATA, case["mask"]))) > 0
            damaged = source.copy()
            damaged[mask] = 0
            result_images = {"original": source, "hidden": damaged}
            body.append(f'<h2>Радиус {radius} px · участок 64×64, показан с увеличением ×4</h2>')
            for name, output in (("lama", BASELINE), ("learned", OUTPUT)):
                record = next(item for item in summary["reports"][name]["rows"] if (item["id"], item["radius"]) == (row["id"], radius))
                path = output / row["id"] / f"{radius}.png"
                assert digest(path) == record["result_sha256"]
                result_images[name] = read_rgb(path)
                shutil.copyfile(path, folder / f"{radius}-{name}.png")
            center_x, center_y = case["centers_xy"][0]
            x, y = int(np.clip(center_x - 32, 0, 448)), int(np.clip(center_y - 32, 0, 448))
            body.append('<div class="row detail">')
            for name, title in (("original", "Исходные пиксели"), ("hidden", "Скрытый участок"), ("lama", "LaMa"), ("learned", "Обученная сеть")):
                filename = f"{radius}-{name}-detail.png"
                Image.fromarray(result_images[name][y:y + 64, x:x + 64]).save(folder / filename)
                body.append(figure(filename, title))
            Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f"{radius}-mask.png")
            body.append('</div><div class="full">' + figure(f'{radius}-mask.png', 'Все скрытые участки')
                        + figure(f'{radius}-lama.png', 'LaMa · полный фрагмент') + figure(f'{radius}-learned.png', 'Обученная сеть · полный фрагмент') + '</div>')
        body.append('<p><a href="../licenses/EasyPortrait-en.pdf">Лицензия данных</a> · <a href="../dataset-provenance.json">Происхождение данных</a></p>')
        (folder / "index.html").write_text(page(row["id"], ''.join(body)), encoding="utf-8")
        pages.append({"path": row["id"] + "/index.html", "images": 22})
        index.append(f'<tr><td><img class="portrait" src="{row["id"]}/original.png" alt="Исходный фрагмент"></td><td>{row["id"]}</td>'
                     f'<td><a href="{row["id"]}/index.html">Три размера и детали</a></td></tr>')
    index.append('</table><p><a href="licenses/EasyPortrait-en.pdf">Лицензия данных</a> · <a href="dataset-provenance.json">Происхождение данных</a> · <a href="report.json">Отчёт</a></p>')
    (DIRECTORY / "index.html").write_text(page('Обучение восстановления кожи: сравнение с LaMa', ''.join(index)), encoding="utf-8")
    report = {"pages": pages, "index_images": 64, "total_images": 1472, "summary_sha256": digest(summary_path),
              "production_enabled": False, "code_sha256": digest(ROOT / "scripts/review_local_repair.py")}
    (DIRECTORY / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"pages": 65, "images": 1472}))


if __name__ == "__main__":
    build()
