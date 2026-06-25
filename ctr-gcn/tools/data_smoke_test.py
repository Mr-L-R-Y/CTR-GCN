#!/usr/bin/env python3
import argparse
import importlib
import sys
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def import_class(path):
    module_name, class_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def main():
    parser = argparse.ArgumentParser(description="Check CTR-GCN feeder output shapes.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    feeder_args = cfg[f"{args.split}_feeder_args"]
    Feeder = import_class(cfg["feeder"])
    dataset = Feeder(**feeder_args)
    loader = DataLoader(dataset, batch_size=cfg.get("batch_size", 2), shuffle=False, num_workers=0)
    data, label, index = next(iter(loader))
    print(f"dataset_len={len(dataset)} split={args.split}")
    print(f"data_shape={tuple(data.shape)} label_shape={tuple(label.shape)} index_shape={tuple(index.shape)}")
    print(f"labels={label.tolist()}")


if __name__ == "__main__":
    main()
