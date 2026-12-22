import json
import time
from pathlib import Path
from threading import Event
from typing import Callable, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .engines import Engines, checkpoint
from .whitening import whiten_teeth
from .photometric import render_rgb
from .imaging import (
    as_rgb8, composite, feather_inside, load_mask, load_rgb, outside_mask_error, save_rgb,
    skin_overlay, thumbnail,
)


class RunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    module: Literal["skin_mask", "heal", "white_teeth", "defect_mask", "portrait_volumes"]
    strength: float = Field(default=0.7, ge=0, le=1)
    region: Literal["face", "body", "both"] = "both"
    threshold: float = Field(default=0.55, ge=0.1, le=0.95)
    skin_only: bool = True
    protect_features: bool = True
    feature_margin: float = Field(default=0.015, ge=0, le=0.05)
    feather: int = Field(default=2, ge=0, le=12)
    photoshop_composite: bool = False
    refine_skin: bool = False
    teeth_threshold: float = Field(default=0.9, ge=0.5, le=0.995)
    detail_skin: bool = False
    proposal_threshold: float = Field(default=0.5, ge=0.05, le=0.95)


def run_pipeline(directory: Path, options: RunOptions, engines: Engines,
                 cancel: Event, progress: Callable[[float, str], None]) -> dict:
    started = time.monotonic()
    checkpoint(cancel)
    if options.module == "defect_mask" and (not options.skin_only or not options.protect_features):
        raise ValueError("Для подсказок Heal обязательны ограничение кожей и защита найденных зон лица.")
    if options.module == "portrait_volumes" and (not options.skin_only or not options.protect_features
            or options.region != 'face' or options.refine_skin or options.detail_skin):
        raise ValueError("Portrait Volumes работает только с лицом, обязательной защитой и собственной маской кожи; дополнительные режимы уточнения пока несовместимы.")
    progress(0.02, "Чтение снимка")
    source, profile = load_rgb(directory / "input.png")
    height, width = source.shape[:2]
    warnings = []
    refinement = {"enabled": False}
    skin_detail = {"enabled": False}
    teeth_analysis = None
    teeth_prediction = None
    proposal_analysis = None
    volume_prediction = None
    volume_analysis = None
    if options.detail_skin and (options.module == 'white_teeth' or options.region == 'body'
                                or (options.module == 'heal' and not options.skin_only)):
        raise ValueError('Детальная маска лица требует область «Лицо» или «Лицо и тело»; для Heal включите ограничение кожей.')
    if options.module == "white_teeth" and options.refine_skin:
        raise ValueError("Уточнение кожи не применяется к маске зубов.")
    if options.refine_skin and options.module == "heal" and not options.skin_only:
        raise ValueError("Для уточнения границ включите ограничение Heal кожей.")
    if options.module == "heal":
        if not (directory / "selection.png").is_file():
            raise ValueError("Выделите дефекты лассо либо проверьте маску подсказок Heal и перенесите её в выделение.")
        selection = load_mask(directory / "selection.png", (height, width))
        if not selection.any():
            raise ValueError("Выделение пустое.")
        if np.count_nonzero(selection) > source.shape[0] * source.shape[1] * 0.1:
            raise ValueError("Heal предназначен для локальных дефектов. Выделено больше 10% снимка.")
        mask = selection
    if options.module == "portrait_volumes":
        progress(.08, "Нейросетевая геометрия лица и анализ освещения")
        volume_prediction = engines.volumes.predict(source, options.threshold, options.feature_margin,
                                                    checkpoint=lambda: checkpoint(cancel))
        mask, volume_analysis = volume_prediction.mask, volume_prediction.report
        warnings.append("Portrait Volumes — экспериментальное усиление оценённого светотеневого рисунка лица. Макияж и пигментация могут влиять на оценку света. Проверьте маску и результат; профессиональное качество не подтверждено.")
        if volume_analysis['rejected']:
            warnings.append(f"Не обработано лиц: {len(volume_analysis['rejected'])}. Возможны малый размер, сложный ракурс или недостаточно надёжная оценка света.")
        if volume_analysis['at_capacity'] or volume_analysis['search_limited']:
            warnings.append("Поиск лиц ограничен: проверьте все лица на снимке.")
    if options.module == "white_teeth":
        progress(.08, "Нейросетевое выделение зубов")
        teeth_prediction = engines.teeth.predict(source, checkpoint=lambda: checkpoint(cancel))
        confidence = teeth_prediction.probability
        teeth_analysis = teeth_prediction.report
        mask = np.where(confidence >= options.teeth_threshold, np.rint(confidence * 255), 0).astype(np.uint8)
        warnings.append("White Teeth — экспериментальный модуль. Маска может пропустить часть зубов или затронуть край губы. Проверьте её перед применением и уменьшите силу при необходимости.")
        if teeth_analysis["fallback"]:
            warnings.append(teeth_analysis["fallback"])
        if teeth_analysis["at_capacity"] or teeth_analysis["search_limited"]:
            warnings.append("Поиск лиц ограничен: проверьте все лица на снимке.")
    if options.module in ("skin_mask", "defect_mask") or (options.module == "heal" and options.skin_only):
        progress(0.08, "Нейросетевая сегментация кожи")
        if options.detail_skin:
            confidence, skin_detail = engines.face_skin.predict(source, options.region, lambda: checkpoint(cancel))
            warnings.append('Детальная маска лица экспериментальная: проверьте очки, волосы, уши и границы. Кожа тела при выборе «Лицо и тело» добавляется отдельной моделью.')
            if skin_detail['fallback']:
                warnings.append(skin_detail['fallback'])
        else:
            confidence = engines.skin.predict(source, options.region)
        checkpoint(cancel)
        skin = np.where(confidence >= options.threshold, np.rint(confidence * 255), 0).astype(np.uint8)
        if options.refine_skin:
            skin, refinement = engines.refiner.refine(
                source, skin, confidence, lambda: checkpoint(cancel),
                lambda p, s: progress(.08 + p * .05, s),
            )
            warnings.append(f"Экспериментальное уточнение SAM2: областей {refinement['refined_regions']}, пропущено {refinement['skipped_regions']}. Проверьте границы: SAM2 сама не распознаёт класс кожи.")
            if refinement["fallback"]:
                warnings.append(refinement["fallback"])
        if options.module in ("skin_mask", "defect_mask"):
            mask = skin
        else:
            mask = np.minimum(mask, skin)
        warnings.append("Тонкие границы маски требуют проверки ретушёром; разрешение карт сегментации ограничено.")
    protected = np.zeros((height, width), dtype=np.uint8)
    face_report = {"enabled": options.protect_features, "detected": 0, "accepted": 0,
                   "rejected": 0, "at_capacity": False, "regions": [], "search_windows": 0,
                   "raw_candidates": 0, "search_limited": False}
    if volume_prediction is not None:
        protected = volume_prediction.protected
        face_report.update({'enabled': True, 'detected': volume_analysis['detected_faces'],
                            'accepted': volume_analysis['accepted_faces'], 'regions': volume_analysis['regions'],
                            'rejected': len(volume_analysis['rejected']), 'at_capacity': volume_analysis['at_capacity'],
                            'search_windows': volume_analysis['search_windows'], 'search_limited': volume_analysis['search_limited']})
    elif teeth_prediction is not None:
        protected = teeth_prediction.protected
        face_report.update({"enabled": True, "detected": teeth_analysis["detected_faces"],
                            "accepted": teeth_analysis["accepted_geometry"], "regions": teeth_analysis["regions"],
                            "at_capacity": teeth_analysis["at_capacity"], "search_windows": teeth_analysis["search_windows"],
                            "search_limited": teeth_analysis["search_limited"]})
    elif options.protect_features:
        progress(0.14, "Распознавание глаз, губ и бровей")
        analysis = engines.faces.protect(source, options.feature_margin, lambda: checkpoint(cancel))
        checkpoint(cancel)
        protected = analysis.mask
        face_report.update({"detected": analysis.detected, "accepted": analysis.accepted,
                            "rejected": analysis.rejected, "at_capacity": analysis.at_capacity,
                            "regions": analysis.regions, "search_windows": analysis.search_windows,
                            "raw_candidates": analysis.raw_candidates, "search_limited": analysis.search_limited})
        if not analysis.accepted:
            warnings.append("Лица не найдены: автоматическая защита глаз, губ и бровей не создана. Проверьте маску вручную.")
        else:
            warnings.append(f"Защита создана для лиц: {analysis.accepted}. Проверьте её границы кнопкой «Защита»; скрытые и мелкие лица могут быть пропущены.")
        if analysis.rejected:
            warnings.append("Часть зон лица не удалось построить по координатам модели. Проверьте эти лица вручную.")
        if analysis.at_capacity:
            warnings.append("Достигнут предел 8 лиц. Дополнительные лица могут остаться без защиты.")
        if analysis.search_limited:
            warnings.append("Пропорции снимка ограничили поиск лиц общим кадром. Мелкие лица могут остаться без защиты.")
    else:
        warnings.append("Автоматическая защита глаз, губ и бровей отключена.")
    if options.module == "defect_mask":
        if not mask.any():
            raise ValueError("Кожа не найдена: проверьте область и порог маски кожи.")
        progress(.2, "Нейросетевые предложения для маски Heal")
        probability, proposal_analysis = engines.proposals.predict(
            source, mask, lambda: checkpoint(cancel), lambda p, s: progress(.2 + p * .6, s))
        mask = np.where(probability >= options.proposal_threshold, mask, 0).astype(np.uint8)
        warnings.append("Это предложения для ручной проверки, не подтверждённые дефекты. Сеть может выделять родинки, веснушки, макияж и волосы. Исключите сохраняемые особенности из маски перед Heal; фотография пока не ретушируется.")
        if proposal_analysis["fallback"]:
            warnings.append(proposal_analysis["fallback"])
        if np.count_nonzero(mask) > mask.size * .1:
            warnings.append("Предложено больше 10% снимка. Сузьте маску перед Heal: он предназначен для локальных участков.")
        del probability
    excluded_pixels = int(np.count_nonzero((mask > 0) & (protected > 0)))
    mask[protected > 0] = 0
    mask = feather_inside(mask, options.feather)
    if not mask.any():
        if options.module == "defect_mask":
            raise ValueError("После порога, защиты и смягчения предложений не осталось. Проверьте настройки или задайте выделение вручную; отсутствие предложений не подтверждает отсутствие дефектов.")
        if options.module == "white_teeth":
            raise ValueError("Зубы не выделены достаточно уверенно. Проверьте видимость зубов и порог; исходник не изменён.")
        if excluded_pixels:
            raise ValueError("Всё выделение попало в защищённые зоны лица. Выберите дефекты вне глаз, губ и бровей или проверьте настройки защиты.")
        raise ValueError("В выбранной области кожа не найдена. Проверьте маску и порог уверенности.")
    checkpoint(cancel)
    if options.module == "heal":
        effect = engines.heal.predict(source, mask, cancel, lambda p, s: progress(0.2 + p * 0.65, s))
        warnings.append("LaMa — универсальная модель восстановления; текстура внутри дефекта может измениться.")
        if engines.heal.fallback:
            warnings.append(engines.heal.fallback)
    elif options.module == "white_teeth":
        progress(.6, "Ограниченная коррекция оттенка зубов")
        effect = whiten_teeth(source, checkpoint=lambda: checkpoint(cancel))
    elif volume_prediction is not None:
        progress(.6, "Светотеневой объём лица в исходном разрешении")
        effect = render_rgb(source, volume_prediction.fields, 'dodge_burn', mask > 0, protected > 0,
                            checkpoint=lambda: checkpoint(cancel))
    else:
        effect = source
    checkpoint(cancel)
    progress(0.88, "Сохранение слоя, маски и предпросмотра")
    save_rgb(directory / "effect.png", effect, profile)
    Image.fromarray(mask).save(directory / "mask.png")
    Image.fromarray(protected).save(directory / "protected.png")
    # Photoshop stores layer opacity as an integer in 0..255.
    effective_strength = (int(options.strength * 255 + .5) / 255
                          if options.photoshop_composite else options.strength)
    result = composite(source, effect, mask, effective_strength)
    save_rgb(directory / "result.png", result, profile)
    thumbnail(source, directory / "before.png", profile)
    preview = (skin_overlay(source, mask, (183, 124, 245)) if options.module == "defect_mask"
               else skin_overlay(source, mask) if options.module == "skin_mask" else result)
    thumbnail(preview,
              directory / "after.png", profile)
    mask_preview = Image.fromarray(mask)
    mask_preview.thumbnail((1200, 1200), Image.Resampling.BILINEAR)
    mask_preview.save(directory / "mask_preview.png")
    protection_preview(source, protected, directory / "protection_preview.png", profile)
    checkpoint(cancel)
    report = {
        "module": options.module, "options": options.model_dump(),
        "width": width, "height": height,
        "bit_depth": source.dtype.itemsize * 8,
        "effective_strength": effective_strength,
        "masked_pixels": int(np.count_nonzero(mask)),
        "protected_pixels": int(np.count_nonzero(protected)),
        "excluded_by_protection": excluded_pixels,
        "protected_max_error": outside_mask_error(result, source, np.where(protected > 0, 0, 255).astype(np.uint8)),
        "face_analysis": face_report,
        "skin_refinement": refinement,
        "skin_detail": skin_detail,
        "teeth_analysis": teeth_analysis,
        "proposal_analysis": proposal_analysis,
        "volume_analysis": volume_analysis,
        "image_unchanged": bool(np.array_equal(source, result)) if options.module == "defect_mask" else None,
        "outside_mask_max_error": outside_mask_error(result, source, mask),
        "seconds": round(time.monotonic() - started, 3),
        "skin_provider": (('EasyPortrait ' + ' + '.join(skin_detail['providers'])
                          + (' + MediaPipe body CPU' if skin_detail['body_provider'] else ''))
                          if options.detail_skin else "MediaPipe CPU") + (" + SAM2 " + refinement["provider"]
            if refinement["enabled"] and refinement.get("provider", "not loaded") != "not loaded" else ""),
        "heal_provider": engines.heal.provider,
        "warnings": warnings,
    }
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    progress(1, "Готово")
    return report


def protection_preview(source: np.ndarray, protected: np.ndarray, path: Path, profile: bytes | None):
    """Overlay only for inspection; never used as a retouching result."""
    image = Image.fromarray(as_rgb8(source))
    image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    small = np.array(image)
    mask = np.array(Image.fromarray(protected).resize(image.size, Image.Resampling.NEAREST))
    color = np.empty_like(small)
    color[:] = [112, 190, 255]
    save_rgb(path, composite(small, color, mask, .65), profile)
