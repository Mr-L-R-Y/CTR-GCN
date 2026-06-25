#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np


def one_hot(labels, num_class):
    out = np.zeros((len(labels), num_class), dtype=np.float32)
    out[np.arange(len(labels)), labels] = 1.0
    return out


def main():
    parser = argparse.ArgumentParser(description="Create a tiny NTU-shaped npz for smoke tests.")
    parser.add_argument("--output", default="data/toy/NTU60_SMOKE.npz")
    parser.add_argument("--train-size", type=int, default=16)
    parser.add_argument("--test-size", type=int, default=8)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--num-class", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    dims = 2 * 25 * 3
    x_train = rng.normal(0, 1, (args.train_size, args.frames, dims)).astype(np.float32)
    x_test = rng.normal(0, 1, (args.test_size, args.frames, dims)).astype(np.float32)
    y_train_label = np.arange(args.train_size) % args.num_class
    y_test_label = np.arange(args.test_size) % args.num_class
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        x_train=x_train,
        y_train=one_hot(y_train_label, args.num_class),
        x_test=x_test,
        y_test=one_hot(y_test_label, args.num_class),
    )
    print(f"wrote {output} train={x_train.shape} test={x_test.shape}")


if __name__ == "__main__":
    main()
