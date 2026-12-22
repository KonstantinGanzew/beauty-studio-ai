"""Compare SAM2 CPU/DirectML numerics and profile actual operator execution."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

from beautystudio.imaging import load_rgb
from beautystudio.model_store import model_path
from beautystudio.refinement import SkinRefiner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source, _ = load_rgb(args.input)
    cpu, auto = SkinRefiner(device="cpu"), SkinRefiner(device="auto")
    cpu._sessions()
    auto._sessions()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    options.enable_profiling = True
    providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    options.profile_file_prefix = str(args.output / "encoder-ort")
    auto.encoder = ort.InferenceSession(str(model_path("skin_refiner_encoder")), options, providers=providers)
    options.profile_file_prefix = str(args.output / "decoder-ort")
    auto.decoder = ort.InferenceSession(str(model_path("skin_refiner_decoder")), options, providers=providers)
    auto.provider = "+".join(auto.encoder.get_providers())
    points = np.array([[512, 512], [20, 20]], np.float32)
    labels = np.array([1, 0], np.int64)
    box = np.array([100, 100, 900, 900], np.float32)
    runs = []
    try:
        for iteration in range(3):
            started = time.monotonic()
            cpu_logits, cpu_scores = cpu.predict(source, points, labels, box)
            cpu_seconds = time.monotonic() - started
            started = time.monotonic()
            auto_logits, auto_scores = auto.predict(source, points, labels, box)
            auto_seconds = time.monotonic() - started
            logit_error = float(np.max(np.abs(cpu_logits - auto_logits)))
            score_error = float(np.max(np.abs(cpu_scores - auto_scores)))
            mask_disagreement = int(np.count_nonzero((cpu_logits > 0) != (auto_logits > 0)))
            assert logit_error < .01 and score_error < .001
            runs.append({"iteration": iteration, "warm": iteration > 0,
                         "cpu_seconds": cpu_seconds, "directml_seconds": auto_seconds,
                         "max_logit_error": logit_error, "max_score_error": score_error,
                         "mask_disagreement_256px": mask_disagreement})
        counts = {}
        for name, session in (("encoder", auto.encoder), ("decoder", auto.decoder)):
            profile_path = Path(session.end_profiling())
            events = json.loads(profile_path.read_text())
            counts[name] = dict(Counter(event.get("args", {}).get("provider") for event in events
                                       if event.get("args", {}).get("provider")))
        assert counts["encoder"].get("DmlExecutionProvider", 0) > 0
        assert counts["decoder"].get("DmlExecutionProvider", 0) > 0
        assert auto.fallback is None
        report = {"input": str(args.input), "session_initialization_included": False,
                  "providers": auto.provider, "runs": runs, "profile_operator_events": counts}
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report), flush=True)
    finally:
        cpu.close()
        auto.close()


if __name__ == "__main__":
    main()
