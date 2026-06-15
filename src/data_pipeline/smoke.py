"""Smoke test: full build on completed small sources, isolated dirs, tiny budgets."""
import hashlib
import json
import os
import shutil

import numpy as np
import yaml

from src.data_pipeline import build, render


def run():
    cfg = render.load_config("configs/data.yaml")
    smoke_root = "/data/cluster/users/golimblevskaia/llama70b-transcoders/data/tokenized/_smoke"
    shutil.rmtree(smoke_root, ignore_errors=True)
    os.makedirs(smoke_root, exist_ok=True)
    cfg["paths"]["cache_dir"] = smoke_root + "/cache"
    cfg["paths"]["out_dir"] = smoke_root + "/out"
    cfg["paths"]["manifest"] = smoke_root + "/manifest.json"
    cfg["train_tokens"] = 2_000_000
    cfg["eval_tokens"] = 100_000
    cfg["tokens_per_shard"] = 400_000  # small shards to force multi-shard
    keep = {"beavertails", "hh-rlhf", "sycophancy-eval", "wildguardmix", "wildjailbreak"}
    cfg["sources"] = [s for s in cfg["sources"] if s["name"] in keep]

    smoke_cfg = smoke_root + "_cfg.yaml"
    with open(smoke_cfg, "w") as fh:
        yaml.safe_dump(cfg, fh)

    build.main(["--config", smoke_cfg, "--jobs", "4", "--max-records", "800", "--repack"])

    idx = json.load(open(cfg["paths"]["out_dir"] + "/train/index.json"))
    print("\nVALIDATION")
    print("  dtype", idx["dtype"], "seq_len", idx["seq_len"], "rows", idx["n_rows"],
          "shards", idx["n_shards"])
    sh = idx["shards"][0]
    mm = np.memmap(cfg["paths"]["out_dir"] + "/train/" + sh["file"], dtype=np.uint32,
                   mode="r", shape=(sh["rows"], idx["seq_len"]))
    flat = np.asarray(mm).reshape(-1)
    print("  bos count shard0:", int((flat == cfg["bos_id"]).sum()),
          " eos count:", int((flat == cfg["eos_id"]).sum()))
    print("  max token id:", int(flat.max()), "(vocab ~128256)")
    h = hashlib.sha256(np.ascontiguousarray(mm).tobytes()).hexdigest()
    print("  sha256 match shard0:", h == sh["sha256"])
    print("SMOKE OK")


if __name__ == "__main__":
    run()
