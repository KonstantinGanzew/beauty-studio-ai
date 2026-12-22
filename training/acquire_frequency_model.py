"""Acquire pinned MIT DeepFSPIS sources/checkpoints; no training photographs."""
import argparse
from pathlib import Path

from beautystudio.model_store import ROOT
from training.acquire_hair_models import acquire


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/deepfspis-source-v1')
    parser.add_argument('--verify-existing', action='store_true')
    args = parser.parse_args()
    acquire(args.output, args.verify_existing, ROOT / 'data/examples/deepfspis-assets-v1.json')
