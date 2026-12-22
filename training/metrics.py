"""Native-pixel evaluation shared by training and standalone ONNX tools."""
import numpy as np

from .data import read_sample


class PixelMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = self.protected_fp = self.protected_n = self.background_n = 0

    def add(self, probability, target, protected, threshold):
        prediction = probability >= threshold
        self.tp += int((prediction & target).sum())
        self.fp += int((prediction & ~target).sum())
        self.fn += int((~prediction & target).sum())
        self.protected_fp += int((prediction & protected).sum())
        self.protected_n += int(protected.sum())
        self.background_n += int((~target).sum())

    def result(self):
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": self.tp / max(1, self.tp + self.fp),
                "recall": self.tp / max(1, self.tp + self.fn),
                "dice_f1": 2 * self.tp / max(1, 2 * self.tp + self.fp + self.fn),
                "iou": self.tp / max(1, self.tp + self.fp + self.fn),
                "protected_false_positive_pixels": self.protected_fp,
                "protected_pixels": self.protected_n,
                "protected_false_positive_rate": self.protected_fp / max(1, self.protected_n),
                "background_false_positive_rate": self.fp / max(1, self.background_n)}


def prediction_tiles(image, predict, tile):
    """Disjoint tiles, edge padding, no image resizing or threshold quantization."""
    for y in range(0, image.shape[0], tile):
        for x in range(0, image.shape[1], tile):
            part = image[y:y + tile, x:x + tile]
            height, width = part.shape[:2]
            part = np.pad(part, ((0, tile - height), (0, tile - width), (0, 0)), mode="edge")
            feeds = np.ascontiguousarray(part.transpose(2, 0, 1)[None], dtype=np.float32) / 255
            output = predict(feeds)
            if output.shape != (1, 1, tile, tile) or not np.isfinite(output).all():
                raise ValueError("Invalid model prediction shape or non-finite probability.")
            if output.min() < 0 or output.max() > 1:
                raise ValueError("Model probabilities must be in [0, 1].")
            yield np.s_[y:y + height, x:x + width], output[0, 0, :height, :width]


def evaluate(predict, data, root, split, tile, threshold=0.5):
    total, rows = PixelMetrics(), []
    for row in data["samples"]:
        if row["split"] != split:
            continue
        image, target, protected = read_sample(root, row)
        metrics = PixelMetrics()
        for area, probability in prediction_tiles(image, predict, tile):
            for accumulator in (metrics, total):
                accumulator.add(probability, target[area], protected[area], threshold)
        rows.append({"id": row["id"], **metrics.result()})
    return {"split": split, "threshold": threshold, "tile_size": tile,
            "pixel_aggregate": total.result(), "per_image": rows}
