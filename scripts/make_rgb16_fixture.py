"""Precision test fixture, NOT an originally captured 16-bit photograph."""
import argparse
from pathlib import Path

import numpy as np

from beautystudio.imaging import load_rgb, save_rgb

def make_fixture(image):
    if image.dtype != np.uint8:
        raise ValueError("Fixture input must be RGB8.")
    fixture = np.empty(image.shape, np.uint16)
    x = np.arange(image.shape[1])[None, :]
    for y in range(0, image.shape[0], 256):
        rows = np.arange(y, min(y + 256, image.shape[0]))[:, None]
        offset = ((x * 17 + rows * 31) % 257 - 128)[..., None]
        fixture[y:y + 256] = np.clip(image[y:y + 256].astype(np.int32) * 257 + offset, 0, 65535).astype(np.uint16)
    return fixture


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    image, profile = load_rgb(args.source)
    save_rgb(args.destination, make_fixture(image), profile)
    print("RGB16 precision fixture generated; no claim of native 16-bit capture.")
