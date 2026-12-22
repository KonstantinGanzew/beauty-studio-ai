"""Label-preserving training views; never applied as a retouching effect."""
import numpy as np

VIEWS = ("identity", "flip_horizontal", "rotate90", "dark_warm", "light_cool")


def transform(rgb, labels, name):
    if (name not in VIEWS or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or labels.dtype != np.uint8 or labels.shape != rgb.shape[:2]
            or not np.isin(labels, (0, 1, 255)).all()):
        raise ValueError("Expected RGB8 pixels, sparse 0/1/255 labels, and a registered training view.")
    if name == "flip_horizontal":
        return rgb[:, ::-1].copy(), labels[:, ::-1].copy()
    if name == "rotate90":
        if rgb.shape[0] != rgb.shape[1]:
            raise ValueError("Rotation requires a square native crop.")
        return np.rot90(rgb).copy(), np.rot90(labels).copy()
    if name == "identity":
        return rgb.copy(), labels.copy()
    value = rgb.astype(np.float32) / 255
    linear = np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)
    exposure, gain = ((-.3, (1.04, 1, .96)) if name == "dark_warm" else (.3, (.96, 1, 1.04)))
    linear = np.clip(linear * np.float32(2**exposure) * np.array(gain, dtype=np.float32), 0, 1)
    srgb = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    return np.clip(np.rint(srgb * 255), 0, 255).astype(np.uint8), labels.copy()
