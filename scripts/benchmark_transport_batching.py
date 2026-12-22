"""Compare validation batching on the identical frozen parent and compact cache."""
import json
import os
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from training.context_transport_ranker import from_state
from training.train_dense_ranker_v2 import checked, load_cache, choices_and_scores as grouped_scores
from training.transport_batching import choices_and_scores

PARENT = ROOT / "runs/native-dense-ranking-v2/cost/checkpoint-002000.pt"
OUTPUT = ROOT / ".artifacts/native-transport-batching-v1.json"


def run():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    _, manifest = checked(verify_cache=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data, _, _, _ = load_cache(manifest)
    model = from_state(torch.load(PARENT, map_location="cpu", weights_only=True)).cuda().eval()
    with torch.inference_mode():
        model(torch.zeros(96, 9, 48, 48, device="cuda"))
        model(torch.zeros(384, 9, 48, 48, device="cuda"))
    torch.cuda.synchronize()
    started = time.monotonic()
    old_choices, old_scores = grouped_scores(model, manifest, data)
    old_elapsed = time.monotonic() - started
    started = time.monotonic()
    new_choices, new_scores = choices_and_scores(model, manifest, data)
    new_elapsed = time.monotonic() - started
    delta = max(float(np.max(np.abs(np.asarray(old_scores[i]) - new_scores[i]))) for i in old_scores)
    changed = sum(old_choices[i] != new_choices[i] for i in old_choices)
    result = {"completed": True, "parent_sha256": digest(PARENT), "candidates": sum(len(v) for v in old_scores.values()),
              "groups": len(old_choices), "old_grouped_chunk_96_seconds": old_elapsed, "new_global_chunk_384_seconds": new_elapsed,
              "max_score_difference": delta, "changed_component_choices": changed, "tolerance": .001,
              "passed": delta < .001 and changed == 0, "precision": "FP32; TF32 disabled",
              "benchmark_scope": "One warmed pass each, grouped first, in the same process with all compact inputs in RAM. Not end-to-end training speed.",
              "code_sha256": {name: digest(ROOT / name) for name in ("training/transport_batching.py", "scripts/benchmark_transport_batching.py")}}
    with OUTPUT.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)
    assert result["passed"]


if __name__ == "__main__":
    run()
