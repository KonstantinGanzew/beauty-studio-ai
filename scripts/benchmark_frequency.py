"""Known analytic structure/texture controls, separate from exact residual reconstruction."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from beautystudio.frequency import FrequencyModel, MODEL_SHA256, reconstruct, split_residual
from beautystudio.model_store import digest


def fixtures():
    y, x = np.mgrid[:512, :512].astype(np.float32)
    flat = np.full((512, 512, 3), 128, np.float32)
    ramp = np.stack([85 + 90 * x / 511, 110 + 55 * y / 511, 100 + 45 * (x + y) / 1022], axis=2)
    step = np.where(x[..., None] < 256, np.array([90, 120, 150]), np.array([175, 155, 105])).astype(
        np.float32
    )
    fine = (6 * np.sin(x * 2 * np.pi / 5) * np.sin(y * 2 * np.pi / 7))[..., None] * np.ones(3)
    noise = np.random.default_rng(42).normal(0, 5, (512, 512, 1)) * np.ones(3)
    chroma = np.stack(
        [
            5 * np.sin(x * 2 * np.pi / 6),
            4 * np.cos(y * 2 * np.pi / 5),
            -5 * np.sin((x + y) * 2 * np.pi / 8),
        ],
        axis=2,
    )
    cases = [
        ("flat-identity", flat, 0),
        ("ramp-identity", ramp, 0),
        ("flat-fine", flat, fine),
        ("ramp-grain", ramp, noise),
        ("edge-grain", step, noise),
        ("ramp-chroma", ramp, chroma),
    ]
    return [
        (
            name,
            np.rint(base + texture).clip(0, 255).astype(np.uint8),
            np.rint(base).clip(0, 255).astype(np.uint8),
        )
        for name, base, texture in cases
    ]


def benchmark(args):
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {
        "protocol": "frequency-analytic-controls-v1",
        "levels": [0.2, 0.5, 0.9],
        "cases": [name for name, _, _ in fixtures()],
        "model_sha256": MODEL_SHA256,
        "hypothesis": "Neural base lowers mean error on textured controls and preserves neutral/gradient controls.",
        "component_gate": {"textured_mean_mae_improvement_min": 0.1, "identity_mae_max_rgb8": 2.0},
        "gate_is_not_professional_beauty_validation": True,
        "seed": 42,
        "training_performed": False,
        "source_hashes": {
            name: digest(Path(__file__).resolve().parents[1] / name)
            for name in ("beautystudio/frequency.py", "scripts/benchmark_frequency.py")
        },
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    model = FrequencyModel(args.model_dir, args.device)
    rows = []
    sections = []
    started = time.perf_counter()
    try:
        for name, source, target in fixtures():
            cards = []
            for label, pixels in [("source", source), ("target", target)]:
                filename = name + "-" + label + ".png"
                Image.fromarray(pixels).save(args.output / filename)
                cards.append(
                    f'<figure><figcaption>{label}</figcaption><img src="{filename}" alt="{label}"></figure>'
                )
            for level in plan["levels"]:
                raw, edges = model.predict_tile(source, level)
                base = np.rint(np.clip(raw, 0, 1) * 255).astype(np.uint8)
                if not np.array_equal(reconstruct(base, *split_residual(source, base)), source):
                    raise ValueError("Analytic reconstruction invariant failed.")
                error = np.abs(base.astype(np.float32) - target)
                row = {
                    "case": name,
                    "level": level,
                    "input_mae": float(np.abs(source.astype(np.float32) - target).mean()),
                    "base_mae": float(error.mean()),
                    "base_max_error": int(error.max()),
                    "mean_rgb_shift": (base.astype(np.float32) - source).mean(axis=(0, 1)).tolist(),
                    "raw_channel_samples_outside_01": int(((raw < 0) | (raw > 1)).sum()),
                    "reconstruction_max_error": 0,
                }
                if name == "edge-grain":
                    row["edge_mae"] = float(error[:, 252:260].mean())
                rows.append(row)
                filename = name + "-base-" + str(level) + ".png"
                Image.fromarray(base).save(args.output / filename)
                cards.append(
                    f'<figure><figcaption>level {level}</figcaption><img src="{filename}" alt="base {level}"></figure>'
                )
            sections.append("<h2>" + name + "</h2><section>" + "".join(cards) + "</section>")
        gates = []
        for level in plan["levels"]:
            selected = [r for r in rows if r["level"] == level]
            identity = max(r["base_mae"] for r in selected if r["case"].endswith("identity"))
            textured = [r for r in selected if not r["case"].endswith("identity")]
            before = float(np.mean([r["input_mae"] for r in textured]))
            after = float(np.mean([r["base_mae"] for r in textured]))
            improvement = 1 - after / before
            gates.append(
                {
                    "level": level,
                    "identity_worst_mae": identity,
                    "textured_mean_input_mae": before,
                    "textured_mean_base_mae": after,
                    "textured_improvement": improvement,
                    "component_gate_passed": identity <= 2 and improvement >= 0.1,
                }
            )
        report = {
            "protocol": plan["protocol"],
            "plan_sha256": digest(args.output / "plan.json"),
            "cases": rows,
            "gates": gates,
            "providers": model.session.get_providers(),
            "fallback": model.fallback,
            "seconds": time.perf_counter() - started,
            "professional_quality_verified": False,
            "production_enabled": False,
        }
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        (args.output / "index.html").write_text(
            """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>Контролируемая структура и текстура</title><style>body{background:#16191f;color:#eee;font:16px/1.5 system-ui;margin:28px}
section{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}figure{margin:0}img{width:100%}a{color:#8ed8eb}</style>
<h1>Контролируемая структура и текстура</h1><p>Аналитические основы и добавленные текстуры с известными компонентами.
Проверка отделяет качество основы от точного восстановления суммой слоёв. Это не эталоны Beauty-ретуши.</p>"""
            + "".join(sections)
            + '<p><a href="report.json">Результаты</a> · <a href="plan.json">Протокол</a></p>',
            encoding="utf-8",
        )
        print(json.dumps({"gates": gates, "seconds": report["seconds"]}))
    finally:
        model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    benchmark(parser.parse_args())
