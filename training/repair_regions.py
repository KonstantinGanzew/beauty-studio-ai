"""Apply a learned repair function to small components at its native training context."""
import cv2
import numpy as np


def repair_regions(rgb, holes, predict):
    if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 64
            or holes.dtype != np.bool_ or holes.shape != rgb.shape[:2]):
        raise ValueError("Expected aligned RGB8 and binary holes, minimum side 64.")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    if count > 65 or any(max(row[2:4]) > 64 for row in stats[1:]):
        raise ValueError("Research context supports at most 64 components, each within 64x64.")
    # Remove hidden pixels before padding: reflected RGB must not expose targets.
    visible = rgb.astype(np.float32) / 255
    visible[holes] = 0
    padded = np.pad(visible, ((64, 64), (64, 64), (0, 0)), mode="reflect")
    padded_mask = np.pad(holes.astype(np.float32), ((64, 64), (64, 64)))
    result = rgb.astype(np.float32) / 255
    for label in range(1, count):
        left, top, width, height = (int(value) for value in stats[label, :4])
        x, y = left + (width - 1) // 2, top + (height - 1) // 2
        window, mask = padded[y:y + 128, x:x + 128].copy(), padded_mask[y:y + 128, x:x + 128].copy()
        restored = predict(window, mask)
        if restored.shape != (128, 128, 3) or restored.dtype != np.float32 or not np.isfinite(restored).all():
            raise ValueError("Invalid learned patch output.")
        y0, x0, y1, x1 = max(0, y - 64), max(0, x - 64), min(rgb.shape[0], y + 64), min(rgb.shape[1], x + 64)
        selected = labels[y0:y1, x0:x1] == label
        prediction = restored[y0 - y + 64:y1 - y + 64, x0 - x + 64:x1 - x + 64]
        result[y0:y1, x0:x1][selected] = np.clip(prediction[selected], 0, 1)
    return result
