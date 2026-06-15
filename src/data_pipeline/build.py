"""Tokenize -> hold-out eval -> global shuffle -> pack -> manifest.

Pipeline
--------
Phase 1 (multiprocess, resumable): render every (source, raw-file) to a token cache
    data/tokenized/cache/<source>/<file>.tokens.bin  (uint32, all docs concatenated)
    data/tokenized/cache/<source>/<file>.offsets.npy (int64, len = ndocs+1)
    data/tokenized/cache/<source>/<file>.meta.json   (completion marker + counts)
  A (source,file) is skipped if its .meta.json already exists.

Phase 2 (single process): per source, list docs, shuffle deterministically (seed), then
  take EVAL docs first (disjoint), then TRAIN docs, up to per-source token budgets.
  Budgets come from mixture fractions; missing sources (gated/failed) have their fraction
  redistributed proportionally over present sources (recorded as substitutions).

Phase 3: globally shuffle the selected doc refs (seed) and pack them back-to-back into
  uint32 memmap shards [rows, seq_len] (~tokens_per_shard each); drop the final partial row.
  Write index.json (dtype, shape, per-shard sha256) per split.

Phase 4: write data/manifest.json.

Run: python -m src.data_pipeline.build --config configs/data.yaml [--jobs N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
from typing import List, Tuple

# Each worker process tokenizes serially; disable intra-tokenizer threading so N worker
# processes don't oversubscribe the allocated cores.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np


def _default_jobs() -> int:
    n = os.environ.get("SLURM_CPUS_PER_TASK")
    if n:
        return max(1, int(n))
    return max(1, (os.cpu_count() or 4) // 2)

from .render import (iter_records, load_config, load_tokenizer, raw_files_for,
                     render_record, source_by_name)

# ---------------------------------------------------------------------------
# Phase 1: tokenize to cache
# ---------------------------------------------------------------------------

_W: dict = {}


def _init_worker(cfg: dict, max_records: int):
    _W["cfg"] = cfg
    _W["tok"] = load_tokenizer(cfg)
    _W["max_records"] = max_records


def _safe(rel: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", rel)


def _cache_paths(cfg: dict, name: str, path: str) -> Tuple[str, str, str, str]:
    cdir = os.path.join(cfg["paths"]["cache_dir"], name)
    rel = os.path.relpath(path, os.path.join(cfg["paths"]["raw_dir"], name))
    base = _safe(rel)
    return (cdir,
            os.path.join(cdir, base + ".tokens.bin"),
            os.path.join(cdir, base + ".offsets.npy"),
            os.path.join(cdir, base + ".meta.json"))


def _render_file(task: Tuple[str, str]):
    cfg, tok, max_records = _W["cfg"], _W["tok"], _W["max_records"]
    name, path = task
    src = source_by_name(cfg, name)
    bos, eos = cfg["bos_id"], cfg["eos_id"]
    cdir, binp, offp, metap = _cache_paths(cfg, name, path)
    os.makedirs(cdir, exist_ok=True)
    if os.path.exists(metap):
        m = json.load(open(metap))
        return (name, m["ndocs"], m["ntokens"], "cached")

    offsets = [0]
    ntok = 0
    n = 0
    with open(binp + ".tmp", "wb") as bf:
        for rec in iter_records(path, src):
            for ids in render_record(rec, src, tok, bos, eos):
                ids.astype(np.uint32).tofile(bf)
                ntok += int(ids.shape[0])
                offsets.append(ntok)
            n += 1
            if max_records and n >= max_records:
                break
    with open(offp + ".tmp", "wb") as fh:
        np.save(fh, np.asarray(offsets, dtype=np.int64))
    os.replace(binp + ".tmp", binp)
    os.replace(offp + ".tmp", offp)
    meta = {"ndocs": len(offsets) - 1, "ntokens": ntok, "src_file": path}
    json.dump(meta, open(metap, "w"))
    return (name, len(offsets) - 1, ntok, "new")


def tokenize_all(cfg: dict, sources: List[dict], jobs: int, max_records: int) -> dict:
    tasks: List[Tuple[str, str]] = []
    for src in sources:
        files = raw_files_for(src, cfg["paths"]["raw_dir"])
        if not files:
            print(f"[tokenize] {src['name']}: NO RAW FILES (skipped)")
            continue
        for f in files:
            tasks.append((src["name"], f))
    print(f"[tokenize] {len(tasks)} file task(s) on {jobs} worker(s)")
    counts: dict = {}
    t0 = time.time()
    if jobs <= 1:
        _init_worker(cfg, max_records)
        results = [_render_file(t) for t in tasks]
    else:
        with mp.get_context("spawn").Pool(jobs, initializer=_init_worker,
                                          initargs=(cfg, max_records)) as pool:
            results = pool.map(_render_file, tasks)
    for name, ndocs, ntok, state in results:
        c = counts.setdefault(name, {"ndocs": 0, "ntokens": 0})
        c["ndocs"] += ndocs
        c["ntokens"] += ntok
    print(f"[tokenize] done in {time.time()-t0:.0f}s")
    for name, c in counts.items():
        print(f"    {name:22} {c['ndocs']:>10} docs  {c['ntokens']/1e6:>9.1f} M tokens")
    return counts

# ---------------------------------------------------------------------------
# Phase 2: per-source doc inventory + budgeted hold-out split
# ---------------------------------------------------------------------------

def _source_docs(cfg: dict, name: str) -> List[Tuple[str, int, int, int]]:
    """Return [(bin_path, start, end, length)] for every doc of a source, file order sorted."""
    files = raw_files_for(source_by_name(cfg, name), cfg["paths"]["raw_dir"])
    docs: List[Tuple[str, int, int, int]] = []
    for path in sorted(files):
        _, binp, offp, metap = _cache_paths(cfg, name, path)
        if not os.path.exists(metap):
            continue
        offs = np.load(offp)
        for i in range(len(offs) - 1):
            s, e = int(offs[i]), int(offs[i + 1])
            docs.append((binp, s, e, e - s))
    return docs


def select(cfg: dict, sources: List[dict]) -> dict:
    seed = cfg["seed"]
    train_total = cfg["train_tokens"]
    eval_total = cfg["eval_tokens"]

    inventory = {}
    for src in sources:
        docs = _source_docs(cfg, src["name"])
        if docs:
            inventory[src["name"]] = docs

    present = [s for s in sources if s["name"] in inventory]
    absent = [s for s in sources if s["name"] not in inventory]
    frac_sum = sum(s["fraction"] for s in present) or 1.0

    plan = {"present": [s["name"] for s in present],
            "absent": [s["name"] for s in absent],
            "substitutions": [], "sources": {}}
    if absent:
        for s in absent:
            plan["substitutions"].append(
                {"source": s["name"], "base_fraction": s["fraction"],
                 "reason": "no raw/cache data (gated-skipped or download failed); "
                           "fraction redistributed proportionally over present sources"})

    train_refs, eval_refs = [], []
    for src in present:
        name = src["name"]
        eff = src["fraction"] / frac_sum
        docs = inventory[name]
        avail = sum(d[3] for d in docs)
        # deterministic per-source shuffle
        rng = np.random.default_rng(seed + (int(hashlib.md5(name.encode()).hexdigest(), 16) % 10_000))
        order = rng.permutation(len(docs))
        tgt_eval = int(round(eff * eval_total))
        tgt_train = int(round(eff * train_total))
        e_tok = t_tok = 0
        e_docs = t_docs = 0
        for idx in order:
            d = docs[idx]
            if e_tok < tgt_eval:
                eval_refs.append(d)
                e_tok += d[3]
                e_docs += 1
            elif t_tok < tgt_train:
                train_refs.append(d)
                t_tok += d[3]
                t_docs += 1
            else:
                break
        plan["sources"][name] = {
            "base_fraction": src["fraction"], "effective_fraction": eff,
            "available_tokens": avail, "available_docs": len(docs),
            "target_train_tokens": tgt_train, "target_eval_tokens": tgt_eval,
            "selected_train_tokens": t_tok, "selected_train_docs": t_docs,
            "selected_eval_tokens": e_tok, "selected_eval_docs": e_docs,
            "shortfall_train": max(0, tgt_train - t_tok),
        }
        flag = "  *SHORTFALL*" if tgt_train - t_tok > 0.01 * tgt_train else ""
        print(f"    {name:22} eff={eff*100:5.2f}%  train {t_tok/1e6:7.1f}M/"
              f"{tgt_train/1e6:.1f}M  eval {e_tok/1e6:5.2f}M{flag}")
    return plan, train_refs, eval_refs

# ---------------------------------------------------------------------------
# Phase 3: shuffle + pack
# ---------------------------------------------------------------------------

class ShardWriter:
    def __init__(self, out_dir: str, split: str, seq_len: int, rows_per_shard: int,
                 total_rows: int):
        self.dir = os.path.join(out_dir, split)
        os.makedirs(self.dir, exist_ok=True)
        self.split = split
        self.seq_len = seq_len
        self.caps = []
        r = total_rows
        while r > 0:
            rr = min(rows_per_shard, r)
            self.caps.append(rr)
            r -= rr
        self.total_tokens = total_rows * seq_len
        self.remaining = self.total_tokens
        self.shards = []
        self.i = -1
        self._open_next()

    def _open_next(self):
        self.i += 1
        rows = self.caps[self.i]
        fname = f"{self.split}_{self.i:05d}.bin"
        path = os.path.join(self.dir, fname)
        self.cur = np.memmap(path, dtype=np.uint32, mode="w+", shape=(rows, self.seq_len))
        self.flat = self.cur.reshape(-1)
        self.cap_tokens = rows * self.seq_len
        self.fill = 0
        self.hash = hashlib.sha256()
        self.cur_meta = {"file": fname, "rows": rows}

    def _finalize(self):
        self.cur.flush()
        del self.flat, self.cur
        self.cur_meta["sha256"] = self.hash.hexdigest()
        self.shards.append(self.cur_meta)

    def write(self, arr: np.ndarray):
        if self.remaining <= 0:
            return
        pos = 0
        while pos < len(arr) and self.remaining > 0:
            room = self.cap_tokens - self.fill
            n = min(room, len(arr) - pos, self.remaining)
            chunk = arr[pos:pos + n]
            self.flat[self.fill:self.fill + n] = chunk
            self.hash.update(np.ascontiguousarray(chunk).tobytes())
            self.fill += n
            pos += n
            self.remaining -= n
            if self.fill == self.cap_tokens:
                self._finalize()
                if self.i + 1 < len(self.caps):
                    self._open_next()
                else:
                    return

    def close(self):
        # finalize a partially-filled last shard if any tokens were written to it
        if self.shards and self.shards[-1]["file"] == self.cur_meta["file"]:
            return
        if self.fill > 0:
            self._finalize()


def pack(refs, cfg, split, seed_offset) -> dict:
    seq_len = cfg["seq_len"]
    rows_per_shard = cfg["tokens_per_shard"] // seq_len
    rng = np.random.default_rng(cfg["seed"] + seed_offset)
    order = rng.permutation(len(refs))
    total_tokens = sum(refs[i][3] for i in order)
    total_rows = total_tokens // seq_len
    if total_rows == 0:
        print(f"[pack:{split}] no full rows (total_tokens={total_tokens}); skipping")
        return {"split": split, "n_rows": 0, "n_tokens": 0, "shards": []}
    print(f"[pack:{split}] {len(refs)} docs, {total_tokens/1e6:.1f}M tokens "
          f"-> {total_rows} rows ({total_rows*seq_len/1e6:.1f}M packed)")
    writer = ShardWriter(cfg["paths"]["out_dir"], split, seq_len, rows_per_shard, total_rows)
    mmaps: dict = {}
    for k, idx in enumerate(order):
        binp, s, e, _ = refs[idx]
        mm = mmaps.get(binp)
        if mm is None:
            mm = np.memmap(binp, dtype=np.uint32, mode="r")
            mmaps[binp] = mm
        writer.write(mm[s:e])
        if writer.remaining <= 0:
            break
    writer.close()
    index = {"dtype": "uint32", "seq_len": seq_len, "n_rows": total_rows,
             "n_tokens": int(total_rows * seq_len), "n_shards": len(writer.shards),
             "shards": writer.shards}
    with open(os.path.join(cfg["paths"]["out_dir"], split, "index.json"), "w") as fh:
        json.dump(index, fh, indent=2)
    print(f"[pack:{split}] wrote {len(writer.shards)} shard(s)")
    return index

# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", type=int, default=_default_jobs())
    ap.add_argument("--only", default="", help="comma-separated source subset (debug)")
    ap.add_argument("--max-records", type=int, default=0, help="cap records/file (smoke test)")
    ap.add_argument("--train-tokens", type=int, default=0, help="override train budget (smoke)")
    ap.add_argument("--eval-tokens", type=int, default=0, help="override eval budget (smoke)")
    ap.add_argument("--repack", action="store_true", help="repack even if index.json exists")
    ap.add_argument("--tokenize-only", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.train_tokens:
        cfg["train_tokens"] = args.train_tokens
    if args.eval_tokens:
        cfg["eval_tokens"] = args.eval_tokens
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    sources = [s for s in cfg["sources"] if not only or s["name"] in only]

    for d in (cfg["paths"]["cache_dir"], cfg["paths"]["out_dir"]):
        os.makedirs(d, exist_ok=True)

    print("=== PHASE 1: tokenize ===")
    counts = tokenize_all(cfg, sources, args.jobs, args.max_records)
    if args.tokenize_only:
        return

    print("=== PHASE 2: budget + hold-out split ===")
    plan, train_refs, eval_refs = select(cfg, sources)

    print("=== PHASE 3: shuffle + pack ===")
    train_idx_path = os.path.join(cfg["paths"]["out_dir"], "train", "index.json")
    eval_idx_path = os.path.join(cfg["paths"]["out_dir"], "eval", "index.json")
    if args.repack or not os.path.exists(eval_idx_path):
        eval_index = pack(eval_refs, cfg, "eval", seed_offset=1000)
    else:
        eval_index = json.load(open(eval_idx_path))
        print("[pack:eval] index.json exists; skip (use --repack)")
    if args.repack or not os.path.exists(train_idx_path):
        train_index = pack(train_refs, cfg, "train", seed_offset=0)
    else:
        train_index = json.load(open(train_idx_path))
        print("[pack:train] index.json exists; skip (use --repack)")

    print("=== PHASE 4: manifest ===")
    manifest = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": cfg["seed"], "seq_len": cfg["seq_len"],
        "bos_id": cfg["bos_id"], "eos_id": cfg["eos_id"],
        "tokenizer": {"model_dir": cfg["paths"]["model_dir"],
                      "revision": cfg["tokenizer_revision"]},
        "targets": {"train_tokens": cfg["train_tokens"], "eval_tokens": cfg["eval_tokens"]},
        "mixture_plan": plan,
        "tokenized_counts": counts,
        "train_index": {k: train_index[k] for k in ("n_rows", "n_tokens", "n_shards")},
        "eval_index": {k: eval_index[k] for k in ("n_rows", "n_tokens", "n_shards")},
        "sources": [],
    }
    for src in cfg["sources"]:
        sdir = os.path.join(cfg["paths"]["raw_dir"], src["name"])
        files_json = os.path.join(sdir, "_files.json")
        dl = json.load(open(files_json)) if os.path.exists(files_json) else {"state": "not-downloaded", "files": []}
        manifest["sources"].append({
            "name": src["name"], "repo": src["repo"], "revision": src["revision"],
            "gated": bool(src.get("gated")), "type": src["type"],
            "base_fraction": src["fraction"], "download_state": dl.get("state"),
            "files": [f["filename"] for f in dl.get("files", [])],
            "raw_bytes": sum(f.get("size", 0) for f in dl.get("files", [])),
            "tokenized": counts.get(src["name"], {}),
            "selection": plan["sources"].get(src["name"]),
        })
    with open(cfg["paths"]["manifest"], "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[manifest] wrote {cfg['paths']['manifest']}")
    print(f"  TRAIN: {train_index['n_tokens']/1e6:.1f}M tokens, {train_index['n_rows']} rows, "
          f"{train_index['n_shards']} shards")
    print(f"  EVAL : {eval_index['n_tokens']/1e6:.1f}M tokens, {eval_index['n_rows']} rows, "
          f"{eval_index['n_shards']} shards")


if __name__ == "__main__":
    main()
