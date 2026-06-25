#!/usr/bin/env python3
import argparse
import importlib
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def import_class(path):
    module_name, class_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    parser = argparse.ArgumentParser(description="CPU model smoke test for CTR-GCN style models.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    Model = import_class(cfg["model"])
    model = Model(**cfg["model_args"]).eval()
    x = torch.randn(
        args.batch_size,
        3,
        args.frames,
        cfg["model_args"]["num_point"],
        cfg["model_args"]["num_person"],
    )
    with torch.no_grad():
        y = model(x)
        for _ in range(args.warmup):
            model(x)
        start = time.perf_counter()
        for _ in range(args.repeat):
            model(x)
        elapsed = (time.perf_counter() - start) / args.repeat
    print(f"model={cfg['model']}")
    print(f"input={tuple(x.shape)} output={tuple(y.shape)}")
    print(f"params={count_parameters(model):,}")
    print(f"cpu_latency_ms_per_batch={elapsed * 1000:.2f}")


if __name__ == "__main__":
    main()
