"""Write a small generated input archive for the README examples."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo-views.npz"))
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz file")

    rng = np.random.default_rng(2026)
    centers = np.repeat(np.array([[-3.0, 0.0], [0.0, 3.0], [3.0, 0.0]]), 32, axis=0)
    view_0 = centers + rng.normal(0, 0.8, size=centers.shape)
    view_1 = centers @ np.array([[0.0, 1.0, -0.5], [1.0, 0.0, 0.5]])
    view_1 += rng.normal(0, 0.8, size=view_1.shape)
    ids = np.asarray([f"sample-{index:03d}" for index in range(len(centers))])
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, sample_ids=ids, view_0=view_0, view_1=view_1)


if __name__ == "__main__":
    main()
