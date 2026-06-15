"""Inspect the built dataset: per-source token stats + decode random packed rows.

Usage
-----
  python -m src.data_pipeline.inspect --config configs/data.yaml                 # stats
  python -m src.data_pipeline.inspect --config configs/data.yaml --decode 4      # + decode rows
  python -m src.data_pipeline.inspect --config configs/data.yaml --split eval --decode 3
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .render import load_config, load_tokenizer


def _load_index(out_dir: str, split: str):
    p = os.path.join(out_dir, split, "index.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def print_stats(cfg: dict):
    man_p = cfg["paths"]["manifest"]
    if os.path.exists(man_p):
        man = json.load(open(man_p))
        print(f"manifest: {man_p}  (generated {man.get('generated')})")
        print(f"tokenizer rev {man['tokenizer']['revision']}  seed {man['seed']}  "
              f"seq_len {man['seq_len']}  bos {man['bos_id']} eos {man['eos_id']}")
        print("\nper-source (target vs selected):")
        tr = man["train_index"]["n_tokens"] or 1
        print(f"  {'source':22} {'state':16} {'base%':>6} {'eff%':>6} "
              f"{'train M':>9} {'eval M':>8} {'mix%':>6}")
        for s in man["sources"]:
            sel = s.get("selection") or {}
            tt = sel.get("selected_train_tokens", 0)
            et = sel.get("selected_eval_tokens", 0)
            eff = sel.get("effective_fraction")
            print(f"  {s['name']:22} {str(s['download_state']):16} "
                  f"{s['base_fraction']*100:6.2f} "
                  f"{(eff*100 if eff is not None else 0):6.2f} "
                  f"{tt/1e6:9.2f} {et/1e6:8.3f} {tt/tr*100:6.2f}")
        if man["mixture_plan"]["substitutions"]:
            print("\nsubstitutions:")
            for sub in man["mixture_plan"]["substitutions"]:
                print(f"  - {sub['source']} (base {sub['base_fraction']*100:.1f}%): {sub['reason']}")
    else:
        print(f"no manifest at {man_p} yet")
    for split in ("train", "eval"):
        idx = _load_index(cfg["paths"]["out_dir"], split)
        if idx:
            print(f"\n[{split}] {idx['n_tokens']/1e6:.1f}M tokens  {idx['n_rows']} rows  "
                  f"{idx['n_shards']} shards (dtype {idx['dtype']}, seq_len {idx['seq_len']})")
            for sh in idx["shards"]:
                print(f"    {sh['file']:20} rows={sh['rows']:>8}  sha256={sh['sha256'][:16]}...")


def decode_rows(cfg: dict, split: str, k: int):
    idx = _load_index(cfg["paths"]["out_dir"], split)
    if not idx or idx["n_rows"] == 0:
        print(f"no {split} shards to decode")
        return
    tok = load_tokenizer(cfg)
    seq_len = idx["seq_len"]
    rng = np.random.default_rng(cfg["seed"])
    sdir = os.path.join(cfg["paths"]["out_dir"], split)
    bos, eos = cfg["bos_id"], cfg["eos_id"]
    print(f"\n=== decoding {k} random {split} rows ===")
    for _ in range(k):
        sh = idx["shards"][rng.integers(len(idx["shards"]))]
        mm = np.memmap(os.path.join(sdir, sh["file"]), dtype=np.uint32,
                       mode="r", shape=(sh["rows"], seq_len))
        r = int(rng.integers(sh["rows"]))
        row = np.asarray(mm[r])
        n_bos = int((row == bos).sum())
        n_eos = int((row == eos).sum())
        print(f"\n--- {sh['file']} row {r}  (bos x{n_bos}, eos x{n_eos}) ---")
        print(tok.decode(row.tolist())[:1600])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="train", choices=["train", "eval"])
    ap.add_argument("--decode", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    print_stats(cfg)
    if args.decode:
        decode_rows(cfg, args.split, args.decode)


if __name__ == "__main__":
    main()
