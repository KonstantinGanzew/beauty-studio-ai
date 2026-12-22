"""Lossless in-memory storage of repeated native donor features; no image compression loss."""
import json
from pathlib import Path

import numpy as np

from beautystudio.model_store import digest


def encode(inputs):
    if inputs.dtype != np.uint8 or inputs.ndim != 4 or inputs.shape[1:] != (9, 48, 48) or not len(inputs):
        raise ValueError("Expected a nonempty uint8 donor group.")
    base = inputs[0].copy()
    support = base[6].reshape(-1) > 0
    if not support.any() or not np.isin(inputs[:, 6:], (0, 255)).all():
        raise ValueError("Binary masks and nonempty support required.")
    if not np.all(inputs[:, :3] == base[:3]) or not np.all(inputs[:, 6:8] == base[6:8]):
        raise ValueError("Target RGB and masks must be shared across the group.")
    donors = inputs[:, 3:6].reshape(len(inputs), 3, -1)
    if not np.all(donors[:, :, ~support] == base[:3].reshape(3, -1)[:, ~support]):
        raise ValueError("Composed donor RGB outside support must equal observed target RGB.")
    pixels = np.ascontiguousarray(donors[:, :, support])
    known = np.packbits(inputs[:, 8].reshape(len(inputs), -1) > 0, axis=1, bitorder="little")
    return base, pixels, known


def decode(base, pixels, known):
    support = base[6].reshape(-1) > 0
    count = len(pixels)
    if base.shape != (9, 48, 48) or pixels.shape != (count, 3, int(support.sum())) or known.shape != (count, 288):
        raise ValueError("Invalid compact donor shapes.")
    result = np.broadcast_to(base, (count, 9, 48, 48)).copy()
    result[:, 3:6].reshape(count, 3, -1)[:, :, support] = pixels
    result[:, 8] = np.unpackbits(known, axis=1, count=2304, bitorder="little").reshape(count, 48, 48) * 255
    return result


class CompactDonors:
    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.groups = self.manifest["groups"]
        self.shape = tuple(self.manifest["inputs_shape"])
        self.dtype = np.dtype(np.uint8)
        for name in ("bases", "pixels", "known"):
            path = directory / (name + ".bin")
            if digest(path) != self.manifest[name + "_sha256"]:
                raise ValueError("Compact cache checksum mismatch.")
            setattr(self, name, np.fromfile(path, dtype=np.uint8))
        self.bases = self.bases.reshape(len(self.groups), 9, 48, 48)
        self.known = self.known.reshape(self.shape[0], 288)
        self.ends = np.asarray([g["start"] + g["count"] for g in self.groups])
        if self.ends[-1] != self.shape[0]:
            raise ValueError("Compact cache group lengths do not match.")
        for value in (self.bases, self.pixels, self.known):
            value.setflags(write=False)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        scalar = isinstance(key, (int, np.integer))
        if isinstance(key, slice):
            indices = np.arange(*key.indices(len(self)), dtype=np.int64)
        else:
            indices = np.asarray([key] if scalar else key)
            if indices.ndim != 1 or indices.dtype.kind not in "iu":
                raise IndexError("Expected integer donor indices.")
            indices = indices.astype(np.int64)
            indices = np.where(indices < 0, indices + len(self), indices)
        if np.any(indices < 0) or np.any(indices >= len(self)):
            raise IndexError("Donor index out of bounds.")
        result = np.empty((len(indices), 9, 48, 48), np.uint8)
        owners = np.searchsorted(self.ends, indices, side="right")
        for owner in np.unique(owners):
            record = self.groups[int(owner)]
            positions = np.flatnonzero(owners == owner)
            selected = indices[positions]
            start = record["pixels_start"]
            stop = start + record["count"] * 3 * record["support_pixels"]
            pixels = self.pixels[start:stop].reshape(record["count"], 3, record["support_pixels"])[selected - record["start"]]
            result[positions] = decode(self.bases[owner], pixels, self.known[selected])
        return result[0] if scalar else result
