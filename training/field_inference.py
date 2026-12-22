"""Native-resolution tiled field prediction and task-specific held-out measurements."""
import json

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from beautystudio.model_store import digest
from beautystudio.photometric import CHANNELS, LUMA, SATURATION_LINEAR, field_contract, render_linear, render_u8, srgb_to_linear

from .data import local_path
from .paired_data import read_pair, validate_pairs


def positions(length, tile):
    last = max(0, length - tile)
    return sorted(set([*range(0, last + 1, tile // 2), last]))


def predict_fields(predict, source, editable, tile, module, limit):
    height, width = source.shape[:2]
    if source.dtype != np.uint8 or editable.dtype != np.bool_ or editable.shape != (height, width):
        raise ValueError("Expected RGB8 and an aligned editable mask.")
    windows = [(y, x) for y in positions(height, tile) for x in positions(width, tile)
               if editable[y:y + tile, x:x + tile].any()]
    if len(windows) > 10_000:
        raise ValueError("More than 10,000 inference tiles; split the image into reviewed regions.")
    output = np.zeros((height, width, CHANNELS[module]), dtype=np.float32)
    total = np.zeros((height, width, 1), dtype=np.float32)
    ramp = np.maximum(0.05, np.hanning(tile)).astype(np.float32)
    window = (ramp[:, None] * ramp[None, :])[..., None]
    for y, x in windows:
        rgb = source[y:y + tile, x:x + tile]
        mask = editable[y:y + tile, x:x + tile]
        h, w = mask.shape
        rgb = np.pad(rgb, ((0, tile - h), (0, tile - w), (0, 0)), mode="edge")
        mask = np.pad(mask, ((0, tile - h), (0, tile - w)))
        inputs = np.concatenate((rgb.astype(np.float32) / 255, mask[..., None]), axis=-1)
        fields = predict(np.ascontiguousarray(inputs.transpose(2, 0, 1)[None]))
        if (fields.shape != (1, CHANNELS[module], tile // 8, tile // 8)
                or not np.isfinite(fields).all() or np.abs(fields).max() > limit + 1e-6
                or (module == "mattifier" and fields.min() < 0)):
            raise ValueError("Field model violated its output contract.")
        fields = cv2.resize(fields[0].transpose(1, 2, 0), (tile, tile), interpolation=cv2.INTER_LINEAR)
        if fields.ndim == 2:
            fields = fields[..., None]
        output[y:y + h, x:x + w] += fields[:h, :w] * window[:h, :w]
        total[y:y + h, x:x + w] += window[:h, :w]
    np.divide(output, np.maximum(total, 1e-8), out=output)
    return output


def task_features(linear, module):
    if module == "mattifier":
        return linear
    if module == "dodge_burn":
        return np.log2((linear * LUMA).sum(axis=-1, keepdims=True) + .001)
    return np.log2((linear[..., [0, 2]] + .001) / (linear[..., 1:2] + .001))


def measure_pair(source, target, editable, protected, fields, module, pair_kind):
    prediction = render_u8(source, fields, module, editable, protected)
    before_sum = after_sum = change_sum = invariant_error = 0.0
    count = outside_error = protected_error = saturated_error = 0
    for y in range(0, source.shape[0], 256):
        area = np.s_[y:y + 256]
        original = srgb_to_linear(source[area] / 255)
        reference = srgb_to_linear(target[area] / 255)
        rendered = render_linear(original, fields[area], module)
        target_feature = task_features(reference, module)
        before = np.abs(task_features(original, module) - target_feature)[editable[area]]
        after = np.abs(task_features(srgb_to_linear(prediction[area] / 255), module) - target_feature)[editable[area]]
        before_sum += float(before.sum(dtype=np.float64))
        after_sum += float(after.sum(dtype=np.float64))
        count += before.size
        difference = np.abs(prediction[area].astype(np.int16) - source[area].astype(np.int16))
        outside = ~editable[area] | protected[area]
        change_sum += float(difference[editable[area]].sum(dtype=np.float64))
        outside_error = max(outside_error, int(difference[outside].max(initial=0)))
        protected_error = max(protected_error, int(difference[protected[area]].max(initial=0)))
        if module == "mattifier":
            error = float(np.maximum(rendered - original, 0).max())
            saturated = original.max(axis=-1) >= SATURATION_LINEAR
            saturated_error = max(saturated_error, int(difference[saturated].max(initial=0)))
        elif module == "skin_tone":
            error = float(np.abs(((rendered - original) * LUMA).sum(axis=-1)).max())
        else:
            a = original / original.sum(axis=-1, keepdims=True).clip(1e-8)
            b = rendered / rendered.sum(axis=-1, keepdims=True).clip(1e-8)
            error = float(np.abs(a - b).max())
        invariant_error = max(invariant_error, error)
    result = {"editable_pixels": int(editable.sum()), "feature_values": count,
              "target_error_before_sum": before_sum, "target_error_after_sum": after_sum,
              "target_error_before": before_sum / max(1, count), "target_error_after": after_sum / max(1, count),
              "outside_max_rgb_error": outside_error, "protected_max_rgb_error": protected_error,
              "mean_editable_rgb_change": change_sum / max(1, int(editable.sum()) * 3),
              "pair_kind": pair_kind, "field_min": float(fields.min()), "field_max": float(fields.max())}
    name = {"skin_tone": "max_float_luminance_drift", "dodge_burn": "max_float_chromaticity_drift",
            "mattifier": "max_float_brightening"}[module]
    result[name] = invariant_error
    if module == "mattifier":
        result["saturated_max_rgb_error"] = saturated_error
    return result, prediction


def evaluate_fields(predict, data, root, split, tile, limit, output=None, max_images=0):
    if output:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Evaluation output must be new or empty.")
        output.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in data["samples"]:
        if row["split"] != split:
            continue
        source, target, editable, protected = read_pair(root, row)
        fields = predict_fields(predict, source, editable, tile, data["task"], limit)
        metrics, prediction = measure_pair(source, target, editable, protected, fields, data["task"], row["pair_kind"])
        record = {"id": row["id"], **metrics}
        if output and len(rows) < max_images:
            folder = output / f"case-{len(rows):05d}"
            folder.mkdir()
            for name, image in (("source", source), ("target", target), ("result", prediction)):
                Image.fromarray(image).save(folder / f"{name}.png")
            for name, mask in (("editable", editable), ("protected", protected)):
                Image.fromarray(mask.astype(np.uint8) * 255).save(folder / f"{name}.png")
            np.savez_compressed(folder / "fields.npz", fields=fields)
            record["assets"] = folder.name
        rows.append(record)
    if not rows:
        raise ValueError("Selected split is empty.")
    count = sum(row["feature_values"] for row in rows)
    corrections = [row for row in rows if row["pair_kind"] == "correction"]
    identities = [row for row in rows if row["pair_kind"] == "identity"]
    correction_count = sum(row["feature_values"] for row in corrections)
    limit_key, units, _, _ = field_contract(data["task"])
    report = {"task": data["task"], "split": split, "tile_size": tile, limit_key: limit,
              "field_units": units,
              "target_error_before": sum(row["target_error_before_sum"] for row in rows) / count,
              "target_error_after": sum(row["target_error_after_sum"] for row in rows) / count,
              "correction_target_error_before": (sum(row["target_error_before_sum"] for row in corrections)
                                                  / correction_count) if correction_count else None,
              "correction_target_error_after": (sum(row["target_error_after_sum"] for row in corrections)
                                                 / correction_count) if correction_count else None,
              "mean_identity_rgb_change": (float(np.mean([row["mean_editable_rgb_change"] for row in identities]))
                                            if identities else None),
              "outside_max_rgb_error": max(row["outside_max_rgb_error"] for row in rows),
              "protected_max_rgb_error": max(row["protected_max_rgb_error"] for row in rows),
              "worst_identity_mean_rgb_change": max(
                  (row["mean_editable_rgb_change"] for row in rows if row["pair_kind"] == "identity"), default=None),
              "per_image": rows, "production_enabled": False,
              "quality_status": "research-evaluation-only",
              "limitations": ["Task errors measure linear RGB, log luminance or log color ratios; not professional quality.",
                              "Numerical invariants do not prove pore preservation or correct skin color."]}
    return report


class FieldCandidate:
    def __init__(self, directory, device="cpu"):
        self.card = json.loads((directory / "model-card.json").read_text(encoding="utf-8"))
        card = self.card
        if (card.get("format_version") != 1 or card.get("architecture") not in ("retouch-field-v1", "retouch-field-context-v2", "retouch-field-pyramid-v3", "retouch-field-blend-transfer-v1", "retouch-field-local-contrast-v4")
                or card.get("module") not in CHANNELS or card.get("production_enabled") is not False):
            raise ValueError("Unsupported research field model card.")
        limit_key, units, channels, renderer = field_contract(card["module"])
        self.module, self.tile, self.limit = card["module"], card["tile_size"], card.get(limit_key)
        if (type(self.tile) is not int or self.tile < 32 or self.tile > 512 or self.tile % 8
                or type(self.limit) not in (float, int) or not 0 < self.limit <= 1
                or card.get("output", {}).get("units") != units
                or card.get("output", {}).get("channels") != channels):
            raise ValueError("Invalid field model geometry or correction limit.")
        self.path = local_path(directory, card["filename"])
        if digest(self.path) != card["sha256"]:
            raise ValueError("Field model checksum mismatch.")
        if device not in ("cpu", "auto"):
            raise ValueError("Inference device must be cpu or auto.")
        self.fallback = None
        self.session = self.create_session(device == "auto")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "image" or inputs[0].shape != [1, 4, self.tile, self.tile]
                or inputs[0].type != "tensor(float)" or len(outputs) != 1 or outputs[0].name != "fields"
                or outputs[0].shape != [1, CHANNELS[self.module], self.tile // 8, self.tile // 8]
                or outputs[0].type != "tensor(float)" or card.get("renderer") != renderer):
            raise ValueError("ONNX graph does not match the field model contract.")

    def create_session(self, gpu):
        providers = ["CPUExecutionProvider"]
        if gpu and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            return ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        except Exception as error:
            if len(providers) == 1:
                raise
            self.fallback = f"DirectML initialization failed: {type(error).__name__}; using CPU."
            return self.create_session(False)

    def predict(self, image):
        try:
            return self.session.run(["fields"], {"image": image})[0]
        except Exception as error:
            if "DmlExecutionProvider" not in self.session.get_providers():
                raise
            self.fallback = f"DirectML execution failed: {type(error).__name__}; using CPU."
            self.session = self.create_session(False)
            return self.session.run(["fields"], {"image": image})[0]

    def dataset(self, manifest):
        data, audit = validate_pairs(manifest)
        if audit["fingerprint"] != self.card["data_audit"]["fingerprint"] or data["task"] != self.module:
            raise ValueError("Evaluation requires the original held-out dataset and matching task.")
        return data, audit
