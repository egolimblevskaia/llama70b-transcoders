"""Resumable, SIZED downloader for the data-pipeline sources.

Per source: resolve files (explicit `files` or glob `patterns` + `max_files`) against the
pinned revision, download into data/raw/<source>/ with hf_hub_download (resumable, hf_transfer),
and write data/raw/<source>/_files.json (resolved revision + file list + sizes).

Gated sources: attempt once; on 403/GatedRepoError print a clear
"SKIPPED-GATED <name>" line and continue (the file list is still recorded as pending so the
source can be fetched later with --only).

Usage
-----
  python -m src.data_pipeline.download --config configs/data.yaml                 # all sources
  python -m src.data_pipeline.download --config configs/data.yaml --only fineweb-edu,starcoderdata
  python -m src.data_pipeline.download --config configs/data.yaml --only lmsys-chat-1m,wildguardmix,wildjailbreak
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys

# enable fast transfer before importing huggingface_hub
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError  # noqa: E402

from .render import hf_token, load_config  # noqa: E402


def resolve_files(api: HfApi, src: dict, token: str) -> list[str]:
    if src.get("files"):
        return list(src["files"])
    all_files = api.list_repo_files(src["repo"], repo_type=src["repo_type"],
                                    revision=src["revision"], token=token)
    matched: list[str] = []
    for pat in src["patterns"]:
        matched += sorted(f for f in all_files if fnmatch.fnmatch(f, pat))
    # de-dup preserving order
    seen, out = set(), []
    for f in matched:
        if f not in seen:
            seen.add(f)
            out.append(f)
    mx = src.get("max_files")
    return out[:mx] if mx else out


def download_source(api: HfApi, src: dict, raw_dir: str, token: str) -> dict:
    name = src["name"]
    sdir = os.path.join(raw_dir, name)
    os.makedirs(sdir, exist_ok=True)
    status = {"name": name, "repo": src["repo"], "revision": src["revision"],
              "gated": bool(src.get("gated")), "files": [], "state": "ok"}
    print(f"[{name}] repo={src['repo']} rev={src['revision'][:12]} gated={src.get('gated')}")
    try:
        files = resolve_files(api, src, token)
    except (GatedRepoError, HfHubHTTPError) as e:
        if src.get("gated"):
            print(f"  SKIPPED-GATED {name}: cannot list files ({type(e).__name__}). "
                  f"Fetch later: --only {name}")
            status["state"] = "skipped-gated"
            _write_files_json(sdir, status)
            return status
        raise
    if not files:
        print(f"  WARNING {name}: no files matched patterns {src.get('patterns')}")
        status["state"] = "no-match"
        _write_files_json(sdir, status)
        return status

    print(f"  resolving {len(files)} file(s)")
    for f in files:
        try:
            local = hf_hub_download(src["repo"], f, repo_type=src["repo_type"],
                                    revision=src["revision"], local_dir=sdir, token=token)
            size = os.path.getsize(local)
            status["files"].append({"filename": f, "size": size})
            print(f"  ok   {size/1e6:9.1f} MB  {f}")
        except (GatedRepoError, HfHubHTTPError) as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if src.get("gated") or code == 403:
                print(f"  SKIPPED-GATED {name}: {f} ({type(e).__name__} {code}). "
                      f"Fetch later: --only {name}")
                status["state"] = "skipped-gated"
                _write_files_json(sdir, status)
                return status
            raise
    _write_files_json(sdir, status)
    print(f"  DONE {name}: {len(status['files'])} files, "
          f"{sum(x['size'] for x in status['files'])/1e9:.2f} GB")
    return status


def _write_files_json(sdir: str, status: dict) -> None:
    with open(os.path.join(sdir, "_files.json"), "w") as fh:
        json.dump(status, fh, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default="", help="comma-separated source names")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    token = hf_token(cfg)
    api = HfApi(token=token)
    raw_dir = cfg["paths"]["raw_dir"]
    os.makedirs(raw_dir, exist_ok=True)

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    sources = [s for s in cfg["sources"] if not only or s["name"] in only]
    if only:
        missing = only - {s["name"] for s in cfg["sources"]}
        if missing:
            print(f"WARNING: unknown source(s) in --only: {sorted(missing)}")

    results = []
    for src in sources:
        try:
            results.append(download_source(api, src, raw_dir, token))
        except Exception as e:  # keep going; one bad source shouldn't kill the run
            print(f"  ERROR {src['name']}: {type(e).__name__}: {str(e).splitlines()[0][:160]}")
            results.append({"name": src["name"], "state": "error", "error": str(e)[:200]})

    print("\n==== SUMMARY ====")
    for r in results:
        nf = len(r.get("files", []))
        gb = sum(x["size"] for x in r.get("files", [])) / 1e9
        print(f"  {r['name']:22} {r['state']:14} {nf:3} files  {gb:6.2f} GB")


if __name__ == "__main__":
    main()
