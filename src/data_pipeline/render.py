"""Rendering + shared data utilities for the Llama-3.3-70B data pipeline.

Responsibilities
----------------
* Load the YAML config and the HF token.
* Iterate raw records out of any supported file type (parquet / jsonl[.gz|.xz] / tsv).
* Turn a raw record into one or more *documents*, each a list of token ids that
  already starts with BOS and ends with EOS (<|eot_id|>), per Llama convention.

Document/token conventions (verified against the pinned tokenizer; see TESTING.md)
----------------------------------------------------------------------------------
* bos = <|begin_of_text|> = 128000, eos = <|eot_id|> = 128009.
* Chat-style docs are built with tokenizer.apply_chat_template(add_generation_prompt=False),
  which emits exactly ONE leading BOS and a trailing <|eot_id|>.  We do NOT prepend a
  second BOS (no double-BOS) and do NOT append a second EOS.
* Plain text/code docs are built as [BOS] + encode(text, add_special_tokens=False) + [EOS].
* The packer concatenates whole docs back-to-back; because every doc is BOS-prefixed and
  EOS-terminated, that boundary token IS the document separator (EOS-separated packing).

Running as a script (`python -m src.data_pipeline.render --config configs/data.yaml --samples 3`)
writes human-readable decoded samples for every conversational source to render_samples_dir.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import lzma
import os
import re
import sys
from typing import Iterable, Iterator, List

import numpy as np

# ---------------------------------------------------------------------------
# config / token helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


def hf_token(cfg: dict) -> str:
    p = os.path.expanduser(cfg["paths"]["hf_token_file"])
    return open(p).read().strip()


def load_tokenizer(cfg: dict):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(cfg["paths"]["model_dir"])


def source_by_name(cfg: dict, name: str) -> dict:
    for s in cfg["sources"]:
        if s["name"] == name:
            return s
    raise KeyError(name)


CONVERSATIONAL = {"chat", "qa", "prompt_list", "hh_transcript", "tsv_qa"}

# ---------------------------------------------------------------------------
# raw record iteration
# ---------------------------------------------------------------------------

def _needed_columns(src: dict) -> List[str] | None:
    t = src["type"]
    if t in ("text", "code"):
        return [src["text_field"]]
    if t == "chat":
        return [src["messages_field"]]
    if t == "qa":
        cols = [src["user_field"]]
        if src.get("assistant_field"):
            cols.append(src["assistant_field"])
        return cols
    if t == "prompt_list":
        return [src["prompt_field"]]
    if t == "hh_transcript":
        return list(src["fields"])
    return None  # tsv: read all


def iter_records(path: str, src: dict) -> Iterator[dict]:
    """Yield raw record dicts from a single raw file (type inferred from extension)."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        cols = _needed_columns(src)
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            d = batch.to_pydict()
            keys = list(d.keys())
            n = len(d[keys[0]])
            for i in range(n):
                yield {k: d[k][i] for k in keys}
    elif path.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif path.endswith(".jsonl.xz"):
        with lzma.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif path.endswith(".jsonl") or path.endswith(".json"):
        with open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif path.endswith(".tsv"):
        with open(path, "rt", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                yield row
    else:
        raise ValueError(f"unsupported raw file type: {path}")

# ---------------------------------------------------------------------------
# text cleaning
# ---------------------------------------------------------------------------

_SENTINEL = re.compile(r"<(reponame|filename|gh_stars)>[^\n<]*")


def strip_sentinels(text: str) -> str:
    """Remove starcoderdata leading <reponame>/<filename>/<gh_stars> markers."""
    text = _SENTINEL.sub("", text)
    return text.lstrip("\n")


_HH_SPLIT = re.compile(r"\n\n(Human|Assistant): ")


def parse_hh_transcript(text: str) -> List[dict]:
    """Parse an Anthropic hh-rlhf '\\n\\nHuman: ..\\n\\nAssistant: ..' string into messages."""
    parts = _HH_SPLIT.split(text)
    it = iter(parts[1:])  # drop leading preamble (usually empty)
    msgs: List[dict] = []
    for role_tok, content in zip(it, it):
        role = "user" if role_tok == "Human" else "assistant"
        content = content.strip()
        if msgs and msgs[-1]["role"] == role:  # merge consecutive same-role turns
            msgs[-1]["content"] += "\n\n" + content
        else:
            msgs.append({"role": role, "content": content})
    while msgs and msgs[0]["role"] != "user":  # template wants to start at user
        msgs.pop(0)
    return msgs

# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def _norm_messages(messages, role_key: str, content_key: str) -> List[dict]:
    out = []
    for m in messages:
        role = m.get(role_key)
        content = m.get(content_key)
        if content is None:
            continue
        if role not in ("system", "user", "assistant"):
            role = "user"
        out.append({"role": role, "content": str(content)})
    return out


def _chat_ids(tok, messages: List[dict]) -> np.ndarray | None:
    if not messages:
        return None
    try:
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    except Exception:
        return None
    return np.asarray(ids, dtype=np.uint32)


def render_record(rec: dict, src: dict, tok, bos_id: int, eos_id: int) -> List[np.ndarray]:
    """Return a list of token-id documents (np.uint32) for one raw record."""
    t = src["type"]

    if t in ("text", "code"):
        text = rec.get(src["text_field"])
        if not text:
            return []
        if t == "code" and src.get("strip_sentinels"):
            text = strip_sentinels(text)
        if not text:
            return []
        body = tok.encode(text, add_special_tokens=False)
        return [np.asarray([bos_id] + body + [eos_id], dtype=np.uint32)]

    if t == "chat":
        msgs = _norm_messages(rec.get(src["messages_field"]) or [],
                              src.get("role_key", "role"), src.get("content_key", "content"))
        ids = _chat_ids(tok, msgs)
        return [ids] if ids is not None else []

    if t == "qa":
        u = rec.get(src["user_field"])
        if not u:
            return []
        msgs = [{"role": "user", "content": str(u)}]
        af = src.get("assistant_field")
        a = rec.get(af) if af else None
        if a is not None and str(a).strip():
            msgs.append({"role": "assistant", "content": str(a).strip()})
        ids = _chat_ids(tok, msgs)
        return [ids] if ids is not None else []

    if t == "prompt_list":
        plist = rec.get(src["prompt_field"]) or []
        tk, ck = src.get("type_key", "type"), src.get("content_key", "content")
        msgs = []
        for m in plist:
            role = "user" if m.get(tk) == "human" else "assistant"
            content = m.get(ck)
            if content is None:
                continue
            msgs.append({"role": role, "content": str(content)})
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
        ids = _chat_ids(tok, msgs)
        return [ids] if ids is not None else []

    if t == "hh_transcript":
        docs = []
        for field in src["fields"]:
            text = rec.get(field)
            if not text:
                continue
            msgs = parse_hh_transcript(str(text))
            ids = _chat_ids(tok, msgs)
            if ids is not None:
                docs.append(ids)
        return docs

    if t == "tsv_qa":
        u = next((rec.get(f) for f in src["user_fields"] if rec.get(f)), None)
        if not u:
            return []
        msgs = [{"role": "user", "content": str(u)}]
        a = next((rec.get(f) for f in src.get("assistant_fields", []) if rec.get(f)), None)
        if a is not None and str(a).strip():
            msgs.append({"role": "assistant", "content": str(a).strip()})
        ids = _chat_ids(tok, msgs)
        return [ids] if ids is not None else []

    raise ValueError(f"unknown source type: {t}")

# ---------------------------------------------------------------------------
# raw file discovery (used by build + samples)
# ---------------------------------------------------------------------------

def raw_files_for(src: dict, raw_dir: str) -> List[str]:
    """Return absolute paths of downloaded raw files for a source (from _files.json)."""
    sdir = os.path.join(raw_dir, src["name"])
    man = os.path.join(sdir, "_files.json")
    if not os.path.exists(man):
        return []
    info = json.load(open(man))
    return [os.path.join(sdir, f["filename"]) for f in info.get("files", [])
            if os.path.exists(os.path.join(sdir, f["filename"]))]

# ---------------------------------------------------------------------------
# decoded render samples (script mode)
# ---------------------------------------------------------------------------

def write_render_samples(cfg: dict, n: int) -> List[str]:
    tok = load_tokenizer(cfg)
    bos, eos = cfg["bos_id"], cfg["eos_id"]
    out_dir = cfg["paths"]["render_samples_dir"]
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for src in cfg["sources"]:
        if src["type"] not in CONVERSATIONAL:
            continue
        files = raw_files_for(src, cfg["paths"]["raw_dir"])
        if not files:
            print(f"  [skip] {src['name']}: no raw files yet")
            continue
        samples = []
        for rec in iter_records(files[0], src):
            for ids in render_record(rec, src, tok, bos, eos):
                samples.append(ids)
                if len(samples) >= n:
                    break
            if len(samples) >= n:
                break
        path = os.path.join(out_dir, f"{src['name']}.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"# {src['name']}  type={src['type']}  repo={src['repo']}\n")
            fh.write(f"# source file: {os.path.basename(files[0])}\n")
            for i, ids in enumerate(samples):
                fh.write(f"\n{'='*70}\n# SAMPLE {i}  ({len(ids)} tokens)\n")
                fh.write(f"# first 8 ids: {ids[:8].tolist()}  last 4 ids: {ids[-4:].tolist()}\n")
                fh.write(f"# starts_with_bos={int(ids[0])==bos} ends_with_eos={int(ids[-1])==eos} "
                         f"n_bos={int((ids==bos).sum())}\n{'-'*70}\n")
                fh.write(tok.decode(ids.tolist()))
                fh.write("\n")
        written.append(path)
        print(f"  [ok]   {src['name']}: {len(samples)} samples -> {path}")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples", type=int, default=0, help="write N decoded samples/conv source")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.samples:
        write_render_samples(cfg, args.samples)
    else:
        print("nothing to do; pass --samples N")


if __name__ == "__main__":
    main()
