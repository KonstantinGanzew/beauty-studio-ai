"""Pinned third-party highlight models for research comparison, never production registration."""
import ast
import hashlib
import math
import numbers
from pathlib import Path
from urllib.request import urlopen

import numpy as np

CANDIDATES = {
    "srnet": {
        "source": "https://github.com/zhiyiYo/Specular-Removal",
        "commit": "6f44a130d2b20568f1a1b1159e32a4ec6b46ef19",
        "copyright": "Copyright (c) 2021 Huang Zhengzhi",
        "files": {
            "network.py": ("https://raw.githubusercontent.com/zhiyiYo/Specular-Removal/"
                           "6f44a130d2b20568f1a1b1159e32a4ec6b46ef19/specular_removal/network.py",
                           "472103bbc1bc6e3ab6839af147e12d3edec1110d3a8da891929c7c571a5b783f"),
            "model.pth": ("https://raw.githubusercontent.com/zhiyiYo/Specular-Removal/"
                          "6f44a130d2b20568f1a1b1159e32a4ec6b46ef19/model/SRNet_2021-07-23_23-00-22.pth",
                          "d20a8b1021cd150cba0fce6738fac997f9283390de134756ecc9710245c2cba8"),
            "LICENSE": ("https://raw.githubusercontent.com/zhiyiYo/Specular-Removal/"
                        "6f44a130d2b20568f1a1b1159e32a4ec6b46ef19/LICENSE",
                        "83d0eae671191a2b629f40dfd14355a0581d4cb16a89885f6ecce5f79ea29b85"),
        },
    },
    "dhan": {
        "source": "https://github.com/CXH-Research/DHAN-SHR",
        "commit": "fc9f43ae1492991c3d8ab7e4ecf772e75b7d2039",
        "copyright": "Copyright (c) 2024 Nick Chen",
        "files": {
            "network.py": ("https://raw.githubusercontent.com/CXH-Research/DHAN-SHR/"
                           "fc9f43ae1492991c3d8ab7e4ecf772e75b7d2039/models/model.py",
                           "0ffd93ec9011a30755124ceff171cffc567cdcb9c526b6088420577aa8d9f02f"),
            "model.pth": ("https://github.com/CXH-Research/DHAN-SHR/releases/download/Weight/model.pth",
                          "83f0dfaa68a455e40256fafae0008c29c5ff6d9e3b4d8df584ec96cb8d917fee"),
            "LICENSE": ("https://raw.githubusercontent.com/CXH-Research/DHAN-SHR/"
                        "fc9f43ae1492991c3d8ab7e4ecf772e75b7d2039/LICENSE",
                        "23f5ab512f98a6f1c6cd915c93c06217c7a84d01fe02e4cc148bfeb1c6155861"),
        },
    },
}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(root, identifiers=None):
    identifiers = list(CANDIDATES) if identifiers is None else list(identifiers)
    if not identifiers or any(identifier not in CANDIDATES for identifier in identifiers):
        raise ValueError("Unknown candidate selection.")
    for identifier in identifiers:
        info = CANDIDATES[identifier]
        folder = root / identifier
        folder.mkdir(parents=True, exist_ok=True)
        for name, (url, checksum) in info["files"].items():
            destination = folder / name
            if destination.exists():
                if file_hash(destination) != checksum:
                    raise ValueError(f"Existing {identifier}/{name} differs; it will not be overwritten.")
                continue
            temporary = destination.with_suffix(destination.suffix + ".part")
            try:
                with urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > 32 * 1024**2:
                            raise ValueError("Candidate file exceeds 32 MiB.")
                        stream.write(chunk)
                if file_hash(temporary) != checksum:
                    raise ValueError(f"Checksum mismatch: {identifier}/{name}")
                temporary.rename(destination)
            finally:
                temporary.unlink(missing_ok=True)


def rearrange(x, pattern, **axes):
    """The six fixed rearrangements used by pinned DHAN; no new runtime dependency."""
    if pattern == "b c h w -> b (h w) c":
        return x.flatten(2).transpose(1, 2)
    if pattern == "b (h w) c -> b c h w":
        return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], axes["h"], axes["w"])
    if pattern == "b c h w -> b c (h w)":
        return x.flatten(2)
    if pattern == "b c (h w) -> b c h w":
        return x.reshape(x.shape[0], x.shape[1], axes["h"], axes["w"])
    if pattern == "b (head c) h w -> b head c (h w)":
        return x.reshape(x.shape[0], axes["head"], x.shape[1] // axes["head"], -1)
    if pattern == "b head c (h w) -> b (head c) h w":
        return x.reshape(x.shape[0], x.shape[1] * x.shape[2], axes["h"], axes["w"])
    raise ValueError(f"Unreviewed tensor rearrangement: {pattern}")


class HighlightCandidate:
    def __init__(self, identifier, root: Path, device="auto"):
        import torch

        if identifier not in CANDIDATES or device not in ("auto", "cpu", "cuda"):
            raise ValueError("Unknown candidate or device.")
        self.identifier, self.info, self.fallback = identifier, CANDIDATES[identifier], None
        self.requested_device = device
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        folder = root / identifier
        for name, (_, checksum) in self.info["files"].items():
            if file_hash(folder / name) != checksum:
                raise ValueError(f"Pinned candidate checksum mismatch: {identifier}/{name}")
        # Execute only reviewed, checksum-pinned model definitions. Do not execute their
        # plotting code, demonstration entrypoints, torchvision imports or download helpers.
        source = folder / "network.py"
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                if identifier == "srnet":
                    node.body = [part for part in node.body if not isinstance(part, ast.FunctionDef)
                                 or part.name in ("__init__", "forward")]
                nodes.append(node)
            elif identifier == "dhan" and isinstance(node, ast.FunctionDef):
                nodes.append(node)
        namespace = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "fft": torch.fft,
                     "math": math, "numbers": numbers, "np": np, "rearrange": rearrange}
        module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
        exec(compile(module, str(source), "exec"), namespace)
        state = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
        if identifier == "dhan":
            state = {key.removeprefix("module."): value for key, value in state["state_dict"].items()}
        self.model = namespace["SRNet" if identifier == "srnet" else "Model"]().eval()
        self.model.load_state_dict(state, strict=True)
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        try:
            self.model.to(self.device)
        except RuntimeError as error:
            if self.requested_device != "auto" or self.device != "cuda":
                raise
            self._cpu_fallback(error)

    def _cpu_fallback(self, error):
        self.fallback = f"CUDA -> CPU: {type(error).__name__}"
        self.model.cpu()
        self.device = "cpu"

    def predict(self, rgb):
        import torch

        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or rgb.shape[0] != rgb.shape[1] or rgb.shape[0] not in (128, 256, 512)):
            raise ValueError("Expected a native RGB8 square tile of 128, 256 or 512 pixels.")
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None] / 255
        try:
            with torch.inference_mode():
                values = self.model(tensor.to(self.device))
        except RuntimeError as error:
            if self.requested_device != "auto" or self.device != "cuda":
                raise
            self._cpu_fallback(error)
            with torch.inference_mode():
                values = self.model(tensor)
        if self.identifier == "srnet":
            values = values[2]
        result = values[0].permute(1, 2, 0).cpu().numpy()
        if result.shape != rgb.shape or not np.isfinite(result).all():
            raise ValueError("Invalid candidate prediction.")
        return np.clip(result, 0, 1)

    def close(self):
        import torch

        self.model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def tiled_prediction(predict, source, tile=256):
    """Native pixels with 50% overlap. This is a declared adaptation of full-frame inference."""
    from .field_inference import positions

    if (source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3
            or min(source.shape[:2]) < 1 or source.shape[0] * source.shape[1] > 24_000_000
            or tile not in (128, 256, 512)):
        raise ValueError("Expected RGB8 <=24 MP and a supported tile size.")
    height, width = source.shape[:2]
    ys, xs = positions(height, tile), positions(width, tile)
    if len(ys) * len(xs) > 10_000:
        raise ValueError("More than 10,000 tiles.")
    output = np.zeros(source.shape, np.float32)
    total = np.zeros((height, width, 1), np.float32)
    ramp = np.maximum(.05, np.hanning(tile)).astype(np.float32)
    window = (ramp[:, None] * ramp[None, :])[..., None]
    for y in ys:
        for x in xs:
            region = source[y:y + tile, x:x + tile]
            h, w = region.shape[:2]
            padded = np.pad(region, ((0, tile - h), (0, tile - w), (0, 0)), mode="reflect")
            prediction = predict(padded)
            if (prediction.shape != padded.shape or not np.isfinite(prediction).all()
                    or prediction.min() < 0 or prediction.max() > 1):
                raise ValueError("Invalid tile prediction.")
            output[y:y + h, x:x + w] += prediction[:h, :w] * window[:h, :w]
            total[y:y + h, x:x + w] += window[:h, :w]
    output /= total
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/highlight-audit-models"))
    parser.add_argument("--candidate", choices=list(CANDIDATES), action="append")
    arguments = parser.parse_args()
    acquire(arguments.output, arguments.candidate)
    print("Pinned research models and licenses verified. No Photoshop modules enabled.")
