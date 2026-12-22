"""Build all twenty native comparisons, including failed ablations and learned masks."""
import html
import json
import re
import shutil

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_heal_footprint import OUTPUT as NATIVE, checked_plan
from scripts.evaluate_multihead import OUTPUT as MULTI
from scripts.evaluate_multihead_blend import OUTPUT as SOFT, checked_blend_plan
from training.data import local_path, read_rgb
from training.retouch_footprint import native_window

DIRECTORY = ROOT / ".artifacts/heal-native-review-v1"


def page(title, body):
    return ('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>' + html.escape(title) + '</title><style>body{background:#17191d;color:#eee;font:16px sans-serif;margin:28px;max-width:1300px}'
            'a{color:#8ed8eb}.row{display:grid;grid-template-columns:repeat(3,minmax(0,384px));gap:16px;margin:12px 0}'
            'figure{margin:0}figure img{width:100%;height:auto}figcaption{text-align:center;line-height:1.5}'
            'table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #444;text-align:left}'
            '.portrait{width:96px}.note{line-height:1.5;color:#c8cbd0}h2{margin-top:42px}</style>'
            '<h1>' + html.escape(title) + '</h1>' + body + '</html>')


def figure(path, caption):
    return f'<figure><a href="{html.escape(path, quote=True)}"><img src="{html.escape(path, quote=True)}" alt="{html.escape(caption, quote=True)}"></a><figcaption>{html.escape(caption)}</figcaption></figure>'


def build():
    plan = checked_plan()
    checked_blend_plan()
    summary_path = ROOT / "docs/results/heal-native-verification-v1.json"
    verification = json.loads(summary_path.read_text(encoding="utf-8"))
    assert verification["completed"] and verification["compositions"] == 300
    experiments = {row["experiment"]: row for row in verification["experiments"]}
    reports = {}
    for name, folder in (("native", NATIVE), ("multihead", MULTI), ("soft", SOFT)):
        assert digest(folder / "report.json") == experiments[name]["report_sha256"]
        reports[name] = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    base = (ROOT / plan["manifest"]).parent
    DIRECTORY.mkdir(exist_ok=False)
    (DIRECTORY / "licenses").mkdir()
    license_path = local_path(base, plan["license_file"])
    assert digest(license_path) == plan["license_sha256"]
    shutil.copyfile(license_path, DIRECTORY / "licenses/SCIN.txt")
    (DIRECTORY / "dataset-provenance.json").write_text(json.dumps(plan["dataset"], indent=2), encoding="utf-8")
    note = ('<p class="note">SCIN · Google Research и участники; SCIN Data Use License. Фрагменты исходных фото, исследовательская обработка и неполная черновая разметка. '
            'Оранжевый — кандидат на исправление, голубой — сохранить, чёрный — неизвестно. Разметка не проверена ретушёром; это не диагноз. '
            'PixelMaster · chocotan; веса объявлены GPL-3.0-or-later, полные права на цели обучения не подтверждены. '
            '20 ранее использованных случаев; 17 train, 3 validation. Уникальность людей не установлена. Профессиональное качество не подтверждено.</p>')
    index = [note, '<p>Auto Heal не включён: ни один вариант не прошёл заданные ограничения. '
             'Мягкое смешивание учитывает выходные маски; прямой RGB и порог 0,5 — диагностические варианты. '
             'Все изображения доступны в полном размере по нажатию. Светлота масок соответствует вероятности 0–1 без усиления контраста.</p><table>']
    pages = []
    titles = {"unrestricted": "Без ограничения кожей", "face": "Маска лица", "both": "Маска лица и тела"}
    for row in plan["samples"]:
        identifier = row["id"]
        assert re.fullmatch(r"[A-Za-z0-9_-]+", identifier)
        folder = DIRECTORY / identifier
        folder.mkdir()
        source = read_rgb(local_path(base, row["image"]))
        labels = np.asarray(Image.open(local_path(base, row["labels"])))
        painted = np.zeros_like(source)
        painted[labels == 1] = (255, 156, 40)
        painted[labels == 0] = (42, 207, 240)
        Image.fromarray(source).save(folder / "source.png")
        Image.fromarray(painted).save(folder / "draft.png")
        with np.load(NATIVE / identifier / "source-masks.npz", allow_pickle=False) as masks:
            protected = native_window(masks["protected"], row["origin_xy"], 384)
            Image.fromarray(protected.astype(np.uint8) * 255).save(folder / "protected.png")
            for name in titles:
                values = native_window(masks[name], row["origin_xy"], 384)
                Image.fromarray(np.rint(values * 255).astype(np.uint8)).save(folder / (name + "-mask.png"))
        body = ['<p><a href="../index.html">Все случаи</a></p>', note,
                f'<p>{html.escape(row["split"])} · {html.escape(row["region_scope"])} · исходные пиксели 384×384, без изменения масштаба.</p>',
                '<div class="row">' + figure('source.png', 'Исходный фрагмент') + figure('draft.png', 'Неполная черновая разметка')
                + figure('protected.png', 'Защита: геометрия и точный чёрный цвет') + '</div>',
                '<h2>RGB-модель: нативный контекст</h2>']
        for mask, title in titles.items():
            body.append('<h3>' + title + '</h3><div class="row">' + figure(mask + '-mask.png', 'Мягкая входная маска'))
            for context in (384, 1024):
                tag = f'{mask}-{context}'
                record = next(item for item in reports["native"]["rows"] if (item["id"], item["mask"], item["context"]) == (identifier, mask, context))
                origin = NATIVE / identifier / (tag + ".png")
                assert digest(origin) == record["result_sha256"]
                shutil.copyfile(origin, folder / (tag + ".png"))
                body.append(figure(tag + '.png', f'Контекст {context}×{context}'))
            body.append('</div>')
        for mask, title in titles.items():
            body.append('<h2>Шесть выходов · ' + title + '</h2><div class="row">')
            record = next(item for item in reports["multihead"]["rows"] if (item["id"], item["mask"]) == (identifier, mask))
            for mode, caption in (("endpoint", "Прямой RGB · диагностика"), ("localized", "Порог 0,5 · диагностика")):
                filename = f'{mask}-512-{mode}.png'
                origin = MULTI / identifier / filename
                assert digest(origin) == record["application"][mode]["result_sha256"]
                shutil.copyfile(origin, folder / filename)
                body.append(figure(filename, caption))
            origin = SOFT / identifier / f'{mask}-512.png'
            soft_row = next(item for item in reports["soft"]["rows"] if (item["id"], item["mask"]) == (identifier, mask))
            assert digest(origin) == soft_row["result_sha256"]
            filename = mask + '-soft.png'
            shutil.copyfile(origin, folder / filename)
            body.append(figure(filename, 'Мягкое смешивание · сила 100%') + '</div><div class="row">')
            raw_path = MULTI / identifier / f'{mask}-512.npy'
            assert digest(raw_path) == record["raw_sha256"]
            raw = np.load(raw_path, allow_pickle=False)
            for channel, head in enumerate(("combined", "acne", "spot"), 3):
                filename = mask + '-' + head + '.png'
                Image.fromarray(np.rint(np.clip(raw[..., channel], 0, 1) * 255).astype(np.uint8)).save(folder / filename)
                body.append(figure(filename, 'Обученная маска: ' + head))
            body.append('</div>')
        body.append('<p><a href="../licenses/SCIN.txt">Условия SCIN</a> · <a href="../dataset-provenance.json">Происхождение данных</a></p>')
        (folder / "index.html").write_text(page(identifier, ''.join(body)), encoding="utf-8")
        pages.append({"path": identifier + "/index.html", "images": 30})
        index.append(f'<tr><td><img class="portrait" src="{identifier}/source.png" alt="Исходный фрагмент"></td><td>{identifier}</td>'
                     f'<td>{row["split"]}</td><td>{row["region_scope"]}</td><td><a href="{identifier}/index.html">Все варианты и маски</a></td></tr>')
    index.append('</table><p><a href="licenses/SCIN.txt">Условия SCIN</a> · <a href="dataset-provenance.json">Происхождение данных</a> · <a href="report.json">Отчёт</a></p>')
    (DIRECTORY / "index.html").write_text(page('Heal: проверка области изменений', ''.join(index)), encoding="utf-8")
    report = {"pages": pages, "index_images": 20, "total_images": 620, "summary_sha256": digest(summary_path),
              "production_enabled": False, "code_sha256": digest(ROOT / "scripts/review_heal_native.py")}
    (DIRECTORY / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"pages": 21, "images": 620}))


if __name__ == "__main__":
    build()
