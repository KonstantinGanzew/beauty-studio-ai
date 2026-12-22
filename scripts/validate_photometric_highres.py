"""Validate photometric rendering on a native high-resolution image, not retouching quality."""
import argparse
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.engines import SkinEngine
from beautystudio.faces import FaceEngine
from beautystudio.imaging import load_rgb, orient_cli_image, save_rgb, thumbnail
from beautystudio.model_store import digest
from training.field_inference import measure_pair


def peak_working_set():
    if os.name != "nt":
        return None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    *[(name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                        "PagefileUsage", "PeakPagefileUsage")]]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a new empty validation output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    input_digest = digest(args.input)
    orient_cli_image(args.input, args.output / "source.png")
    source, profile = load_rgb(args.output / "source.png")
    height, width = source.shape[:2]
    print(json.dumps({"stage": "loaded-native-image", "width": width, "height": height}), flush=True)
    skin, face = SkinEngine(), FaceEngine()
    try:
        editable = skin.predict(source) >= .7
        protection = face.protect(source)
        protected = protection.mask > 0
        editable &= ~protected
    finally:
        skin.close()
        face.close()
    if not editable.any() or not protected.any():
        raise ValueError("Fixture needs detected skin and protected face regions for this test.")
    Image.fromarray(editable.astype(np.uint8) * 255).save(args.output / "editable.png")
    Image.fromarray(protected.astype(np.uint8) * 255).save(args.output / "protected.png")
    thumbnail(source, args.output / "source-preview.png", profile)
    report = {"purpose": "native-resolution photometric renderer invariants with known test fields",
              "ai_retouching_quality_evaluated": False, "professional_model_trained_on_image": False,
              "input_sha256": input_digest, "width": width, "height": height,
              "megapixels": width * height / 1e6, "upscaled": False,
              "editable_pixels": int(editable.sum()), "protected_pixels": int(protected.sum()),
              "faces_accepted": protection.accepted, "face_search_windows": protection.search_windows,
              "modules": {}, "source_provenance": json.loads(args.provenance.read_text(encoding="utf-8")) if args.provenance else None}
    yy = np.linspace(-np.pi, np.pi, height, dtype=np.float32)[:, None]
    xx = np.linspace(-np.pi, np.pi, width, dtype=np.float32)[None, :]
    for module, channels in (("skin_tone", 2), ("dodge_burn", 1)):
        fields = np.empty((height, width, channels), dtype=np.float32)
        if module == "skin_tone":
            fields[..., 0] = .07 * np.sin(yy) * np.cos(xx)
            fields[..., 1] = -.05 * np.cos(yy) * np.sin(xx)
        else:
            fields[..., 0] = .25 * np.sin(yy) * np.cos(xx)
        print(json.dumps({"stage": "render-and-check", "module": module}), flush=True)
        started = time.perf_counter()
        metrics, result = measure_pair(source, source, editable, protected, fields, module, "identity")
        metrics["render_and_measure_seconds"] = time.perf_counter() - started
        assert metrics["outside_max_rgb_error"] == metrics["protected_max_rgb_error"] == 0
        invariant = "max_float_luminance_drift" if module == "skin_tone" else "max_float_chromaticity_drift"
        assert metrics[invariant] < 1e-6
        # This deliberately applies known nonzero fields; target-error is not a quality score here.
        metrics.pop("target_error_before_sum")
        metrics.pop("target_error_after_sum")
        save_rgb(args.output / f"{module}.png", result, profile)
        thumbnail(result, args.output / f"{module}-preview.png", profile)
        report["modules"][module] = metrics
        del fields, result
    report["peak_process_working_set_bytes"] = peak_working_set()
    report["input_file_unchanged"] = digest(args.input) == input_digest
    assert report["input_file_unchanged"]
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"megapixels": report["megapixels"], "invariants": "passed", "source_unchanged": True,
                      "peak_process_working_set_bytes": report["peak_process_working_set_bytes"]}))


if __name__ == "__main__":
    main()
