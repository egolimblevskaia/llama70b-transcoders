"""Delphi (EleutherAI) auto-interp for our exported skip transcoders.

Verified against reference/delphi source (2026-06-12):

  * delphi natively loads sparsify/gemma-scope SAEs (delphi/sparse_coders/*) —
    our circuit-tracer-format transcoders are neither, so we BYPASS
    load_hooks_sparse_coders and hand `LatentCache` our own
    {hookpoint: encode_fn} dict (cache.py only needs a callable
    activations -> dense latents [B,S,d_f]; see LatentCache.run).
  * transcode=True makes collect_activations capture the hookpoint module's
    INPUT (collect_activations.py:32-36); with hookpoint "layers.L.mlp" on the
    bare AutoModel that is the post_attention_layernorm output == mlp.hook_in,
    exactly what our transcoders consume (raw space — export already folded the
    norm scalers in). Latents are computed in JumpReLU(threshold) mode.
  * Explainer/scorer over an OpenAI-compatible endpoint: delphi's OpenRouter
    client (clients/openrouter.py) POSTs {model, messages, max_tokens,
    temperature} with a Bearer token to a configurable `base_url` (full
    chat-completions URL). Any OpenAI-compatible /v1/chat/completions endpoint
    works; vllm is NOT needed in this image. The stock `python -m delphi` CLI
    hardcodes openrouter.ai, hence this custom pipeline script.
  * Scorers: detection + fuzz (DetectionScorer / FuzzingScorer), per the brief
    (sweep: 100 latents/layer; final: >= 200).

Two phases (run separately; cache needs GPUs, scoring only needs the API):

    python -m src.evals.delphi_autointerp --config configs/eval_sweep.yaml --phase cache
    python -m src.evals.delphi_autointerp --config configs/eval_sweep.yaml --phase score

Config block (under `autointerp:` in the eval yaml): see configs/eval_sweep.yaml.

Cache layout produced (delphi-standard, consumed by LatentDataset):
    <out_dir>/latents/layers.<L>.mlp/<start>_<end>.safetensors + config.json
    <out_dir>/explanations/<latent>.txt
    <out_dir>/scores/<scorer>/<latent>.txt
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from functools import partial
from pathlib import Path

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DELPHI_PATH = os.path.join(_PROJECT_ROOT, "reference", "delphi")
for p in (_PROJECT_ROOT, _DELPHI_PATH):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.evals.reader import EvalShardReader  # noqa: E402
from src.evals.transcoders import EvalTranscoder  # noqa: E402


def install_optional_dep_stubs() -> None:
    """Stub delphi's optional heavy deps that the train image doesn't have.

    delphi imports vllm (clients/__init__ -> offline.py), faiss and
    sentence_transformers (latents/__init__ -> constructors.py) at MODULE
    IMPORT time, but only USES them for the offline vllm explainer and FAISS
    hard-negatives — neither of which this pipeline uses (OpenAI-compatible
    endpoint + random non-activating examples). Stubbing keeps the rest of
    delphi importable; touching a stubbed symbol raises RuntimeError.
    """
    import importlib.machinery
    import importlib.util
    import types

    stubs = {
        "vllm": ("LLM", "SamplingParams"),
        "vllm.inputs": ("TokensPrompt",),
        "vllm.distributed": (),
        "vllm.distributed.parallel_state":
            ("destroy_distributed_environment", "destroy_model_parallel"),
        "faiss": ("IndexFlatL2", "read_index", "write_index", "IO_FLAG_MMAP"),
        "sentence_transformers": ("SentenceTransformer",),
    }
    # Decide availability per ROOT package before touching sys.modules.
    roots = {name.split(".")[0] for name in stubs}
    missing = {r for r in roots
               if r not in sys.modules and importlib.util.find_spec(r) is None}

    for name, attrs in stubs.items():
        if name.split(".")[0] not in missing or name in sys.modules:
            continue

        class _Unavailable:
            _dep = name

            def __init__(self, *a, **k):
                raise RuntimeError(f"{self._dep} is not installed in this image")

        mod = types.ModuleType(name)
        # Give the stub a real __spec__ — transformers (and others) probe
        # importlib.util.find_spec("faiss"), which raises ValueError on a module
        # whose __spec__ is None (the ModuleType default). Caused the cache crash.
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        for a in attrs:
            setattr(mod, a, _Unavailable)
        sys.modules[name] = mod

    # orjson: FUNCTIONAL stdlib-json shim (delphi uses dumps/loads only; orjson
    # returns bytes from dumps). Only installed when orjson is absent.
    if "orjson" not in sys.modules and importlib.util.find_spec("orjson") is None:
        import dataclasses as _dc
        import json as _json

        def _dumps(obj, option=None, default=None):
            # Match orjson: it serializes dataclasses natively. Stdlib json does
            # not, so provide a fallback (delphi scorers emit ClassifierOutput
            # dataclasses; also handle tensors/np + generic objects).
            def _fallback(o):
                if default is not None:
                    try:
                        return default(o)
                    except TypeError:
                        pass
                if _dc.is_dataclass(o) and not isinstance(o, type):
                    return _dc.asdict(o)
                if hasattr(o, "tolist"):
                    return o.tolist()
                if hasattr(o, "__dict__"):
                    return vars(o)
                return str(o)
            return _json.dumps(obj, default=_fallback).encode()

        mod = types.ModuleType("orjson")
        mod.dumps = _dumps
        mod.loads = _json.loads
        mod.OPT_SERIALIZE_NUMPY = 0
        mod.JSONDecodeError = _json.JSONDecodeError
        sys.modules["orjson"] = mod

    # asyncer: FUNCTIONAL shim — delphi only uses asyncify(fn) (loader.py),
    # which is "run sync fn in a worker thread"; asyncio.to_thread is equivalent.
    if "asyncer" not in sys.modules and importlib.util.find_spec("asyncer") is None:
        import asyncio as _asyncio
        import functools as _functools

        def _asyncify(fn):
            @_functools.wraps(fn)
            async def wrapper(*a, **k):
                return await _asyncio.to_thread(fn, *a, **k)
            return wrapper

        mod = types.ModuleType("asyncer")
        mod.asyncify = _asyncify
        sys.modules["asyncer"] = mod

    # aiofiles: FUNCTIONAL shim — delphi only does
    # `async with aiofiles.open(p) as f: await f.read()` (explainer.py).
    if "aiofiles" not in sys.modules and importlib.util.find_spec("aiofiles") is None:
        import builtins as _builtins

        class _AsyncFile:
            def __init__(self, f):
                self._f = f

            async def read(self, *a):
                return self._f.read(*a)

            async def write(self, data):
                return self._f.write(data)

        class _AsyncOpenCtx:
            def __init__(self, *a, **k):
                self._a, self._k = a, k

            async def __aenter__(self):
                self._f = _builtins.open(*self._a, **self._k)
                return _AsyncFile(self._f)

            async def __aexit__(self, *exc):
                self._f.close()
                return False

        mod = types.ModuleType("aiofiles")
        mod.open = _AsyncOpenCtx
        sys.modules["aiofiles"] = mod


install_optional_dep_stubs()


def resolve_path(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(_PROJECT_ROOT, p)


def hookpoint_name(layer: int) -> str:
    return f"layers.{layer}.mlp"  # bare AutoModel (LlamaModel) module path


# ---------------------------------------------------------------------- cache
def load_truncated_base_model(model_path: str, max_layer: int, dtype_name: str):
    """Bare decoder stack truncated to max_layer+1 (same trick as
    src/training/model_harvest.py) — caching never needs deeper layers."""
    import torch
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(model_path)
    assert max_layer < config.num_hidden_layers
    config.num_hidden_layers = max_layer + 1
    model = AutoModel.from_pretrained(
        model_path,
        config=config,
        torch_dtype=getattr(torch, dtype_name),
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)
    return model


def load_eval_tokens(acfg: dict, data_cfg: dict):
    """Memmap eval shards -> [n_rows, cache_ctx_len] int64 tensor.

    Rows are packed 2048-token sequences; we reshape to delphi's shorter
    cache_ctx_len (must divide seq_len)."""
    import torch

    reader = EvalShardReader(
        resolve_path(data_cfg["tokenized_dir"]),
        seq_len=data_cfg.get("seq_len"),
        start_row=int(acfg.get("start_row", 0)),
        max_tokens=int(acfg["n_tokens"]),
    )
    rows = []
    while True:
        b = reader.next_batch(256)
        if b is None:
            break
        rows.append(torch.from_numpy(b))
    tokens = torch.cat(rows, 0)
    ctx = int(acfg.get("cache_ctx_len", 256))
    assert tokens.shape[1] % ctx == 0, (tokens.shape, ctx)
    return tokens.reshape(-1, ctx)


def run_cache(cfg: dict) -> None:
    import torch

    from delphi.config import CacheConfig
    from delphi.latents import LatentCache

    acfg = cfg["autointerp"]
    layers = sorted(int(x) for x in acfg["layers"])
    out_dir = Path(resolve_path(acfg["out_dir"]))
    latents_path = out_dir / "latents"
    latents_path.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log"
    log_path.mkdir(parents=True, exist_ok=True)

    model_path = resolve_path(cfg["model"]["path"])
    dtype_name = cfg["model"].get("dtype", "bfloat16")
    model = load_truncated_base_model(model_path, max(layers), dtype_name)

    # encode fns from the EXPORTED raw-space transcoders (JumpReLU thresholds)
    export_dir = resolve_path(acfg["export_dir"])
    hook_to_encode = {}
    for L in layers:
        device = next(model.layers[L].mlp.parameters()).device
        tc = EvalTranscoder.from_export_dir(
            export_dir, L, device=device, dtype=getattr(torch, dtype_name))
        hook_to_encode[hookpoint_name(L)] = tc.encode_dense

    tokens = load_eval_tokens(acfg, cfg["data"])
    print(f"[delphi] caching {acfg['n_tokens']:_} tokens, layers {layers}, "
          f"tokens tensor {tuple(tokens.shape)}")

    cache = LatentCache(
        model, hook_to_encode,
        batch_size=int(acfg.get("batch_size", 8)),
        transcode=True,  # capture mlp INPUT (post_attention_layernorm output)
        log_path=log_path,
    )
    cache.run(int(acfg["n_tokens"]), tokens)
    cache.generate_statistics_cache()
    cache.save_splits(n_splits=int(acfg.get("n_splits", 5)), save_dir=latents_path)

    cache_cfg = CacheConfig(
        dataset_repo="local:data/tokenized/eval",
        dataset_split="eval",
        cache_ctx_len=int(acfg.get("cache_ctx_len", 256)),
        n_tokens=int(acfg["n_tokens"]),
        n_splits=int(acfg.get("n_splits", 5)),
        batch_size=int(acfg.get("batch_size", 8)),
    )
    cache.save_config(latents_path, cache_cfg, model_name=model_path)
    print(f"[delphi] cache written to {latents_path}")


# ---------------------------------------------------------------------- score
def select_latents(out_dir: Path, hookpoints: list[str], n: int, strategy: str):
    """Pick which latents to explain. 'first' = delphi default (0..n-1);
    'first_alive' = first n that actually fired during caching (recommended:
    avoids burning explainer calls on dead features)."""
    import torch

    if strategy == "first":
        return {h: torch.arange(n) for h in hookpoints}
    counts_path = out_dir / "log" / "hookpoint_firing_counts.pt"
    if not counts_path.exists():
        print(f"[delphi] {counts_path} missing; falling back to 'first'")
        return {h: torch.arange(n) for h in hookpoints}
    counts = torch.load(counts_path, weights_only=True)
    out = {}
    for h in hookpoints:
        alive = (counts[h] > 0).nonzero(as_tuple=True)[0]
        if alive.numel() < n:
            print(f"[delphi] WARNING {h}: only {alive.numel()} alive latents < {n}")
        out[h] = alive[:n]
    return out


async def run_score_async(cfg: dict) -> None:
    import orjson
    from transformers import AutoTokenizer

    from delphi.clients import OpenRouter
    from delphi.config import ConstructorConfig, SamplerConfig
    from delphi.explainers import DefaultExplainer
    from delphi.latents import LatentDataset
    from delphi.pipeline import Pipe, Pipeline, process_wrapper
    from delphi.scorers import DetectionScorer, FuzzingScorer

    acfg = cfg["autointerp"]
    ecfg = acfg["explainer"]
    out_dir = Path(resolve_path(acfg["out_dir"]))
    latents_path = out_dir / "latents"
    explanations_path = out_dir / "explanations"
    scores_path = out_dir / "scores"
    explanations_path.mkdir(parents=True, exist_ok=True)

    api_key_env = ecfg.get("api_key_env", "OPENAI_API_KEY")
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"env var {api_key_env} not set (explainer API key)")

    import asyncio as _aio
    import time as _time

    import httpx

    class AzureChatClient(OpenRouter):
        """OpenRouter client adapted for Azure OpenAI + GPT-5 reasoning models.

        Differences from delphi's OpenRouter (all verified against the
        hhi-autointerp endpoint on 2026-06-12/13):
          * auth via 'api-key' header, not 'Authorization: Bearer';
          * 'max_completion_tokens' not 'max_tokens' (reasoning models);
          * temperature OMITTED — gpt-5* rejects any non-default value (400);
          * token budget must cover hidden reasoning tokens, so it is large;
          * 429/5xx -> exponential backoff honoring Retry-After;
          * a process-global min-interval throttle so we stay polite when a
            colleague shares the same Azure resource.
        """
        _rl_lock = _aio.Lock()
        _rl_next = 0.0  # earliest wall-clock time the next request may start

        def __init__(self, *a, min_interval_s=0.0, max_completion_tokens=8000,
                     send_temperature=False, max_retries=8, **kw):
            super().__init__(*a, **kw)
            self.headers = {"api-key": api_key, "Content-Type": "application/json"}
            self.min_interval_s = float(min_interval_s)
            self.max_completion_tokens = int(max_completion_tokens)
            self.send_temperature = bool(send_temperature)
            self._max_retries = int(max_retries)
            self.client = httpx.AsyncClient(timeout=httpx.Timeout(float(ecfg.get("timeout_s", 180.0))))

        async def _throttle(self):
            if self.min_interval_s <= 0:
                return
            async with AzureChatClient._rl_lock:
                now = _time.monotonic()
                wait = AzureChatClient._rl_next - now
                if wait > 0:
                    await _aio.sleep(wait)
                    now = _time.monotonic()
                AzureChatClient._rl_next = now + self.min_interval_s

        async def generate(self, prompt, max_retries=None, **kwargs):
            max_retries = self._max_retries if max_retries is None else max_retries
            data = {
                "model": self.model,
                "messages": prompt,
                "max_completion_tokens": kwargs.pop("max_tokens", self.max_completion_tokens),
            }
            if self.send_temperature:
                data["temperature"] = self.temperature
            delay = 2.0
            for attempt in range(max_retries):
                await self._throttle()
                try:
                    resp = await self.client.post(url=self.url, json=data, headers=self.headers)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        ra = resp.headers.get("retry-after")
                        sleep_s = float(ra) if ra else delay
                        from delphi import logger
                        logger.warning(f"HTTP {resp.status_code}; backoff {sleep_s:.0f}s "
                                       f"(attempt {attempt + 1}/{max_retries})")
                        await _aio.sleep(sleep_s)
                        delay = min(delay * 2, 90.0)
                        continue
                    body = resp.json()
                    if "choices" not in body:
                        # Azure error payloads (content filter, quota, bad request) carry
                        # no "choices" -> log the real reason, not a blind KeyError.
                        from delphi import logger
                        logger.warning(f"HTTP {resp.status_code} no-choices body: "
                                       f"{str(body)[:300]} (attempt {attempt + 1}/{max_retries})")
                        if "content_filter" in str(body).lower():
                            # Deterministic rejection: retrying is pointless. Return an
                            # empty Response -> explainer emits "could not be parsed"
                            # and the pipeline skips this latent instead of dying.
                            from delphi.clients.client import Response
                            return Response(text="")
                        await _aio.sleep(delay)
                        delay = min(delay * 2, 90.0)
                        continue
                    return self.postprocess(resp)
                except Exception as e:  # noqa: BLE001
                    from delphi import logger
                    logger.warning(f"attempt {attempt + 1}: {e!r}; backoff {delay:.0f}s")
                    await _aio.sleep(delay)
                    delay = min(delay * 2, 90.0)
            # Terminal failure: don't kill the whole scoring pipeline over one latent.
            from delphi import logger
            logger.error(f"Azure generate failed after {max_retries} attempts; "
                         f"returning empty response (latent will be skipped)")
            from delphi.clients.client import Response
            return Response(text="")

    is_azure = ecfg.get("auth_style", "bearer") == "azure"
    client_cls = AzureChatClient if is_azure else OpenRouter
    client = client_cls(
        ecfg["model"],
        api_key=api_key,
        base_url=ecfg["base_url"],
        max_tokens=int(ecfg.get("max_tokens", 8000)),
        temperature=float(ecfg.get("temperature", 1.0)),
        **({"min_interval_s": float(ecfg.get("min_interval_s", 0.0)),
            "max_completion_tokens": int(ecfg.get("max_completion_tokens", 8000)),
            "send_temperature": bool(ecfg.get("send_temperature", False)),
            "max_retries": int(ecfg.get("max_retries", 8))} if is_azure else {}),
    )

    hookpoints = [hookpoint_name(int(L)) for L in acfg["layers"]]
    latent_dict = select_latents(
        out_dir, hookpoints,
        n=int(acfg.get("latents_per_layer", 100)),
        strategy=acfg.get("latent_selection", "first_alive"),
    )
    tokenizer = AutoTokenizer.from_pretrained(resolve_path(cfg["model"]["path"]))

    dataset = LatentDataset(
        raw_dir=latents_path,
        # Cap examples/latent for cost: defaults are 40 (explainer) + 50 (scorer)
        # ~= 90 examples' worth of tokens per latent. ~20 is plenty (user 2026-06-22).
        sampler_cfg=SamplerConfig(
            n_examples_train=int(acfg.get("n_examples_train", 20)),
            n_examples_test=int(acfg.get("n_examples_test", 20)),
        ),
        constructor_cfg=ConstructorConfig(
            example_ctx_len=int(acfg.get("example_ctx_len", 32)),
            min_examples=int(acfg.get("min_examples", 200)),
        ),
        modules=hookpoints,
        latents=latent_dict,
        tokenizer=tokenizer,
    )

    def explainer_postprocess(result):
        with open(explanations_path / f"{result.record.latent}.txt", "wb") as f:
            f.write(orjson.dumps(result.explanation))
        return result

    explainer_pipe = Pipe(process_wrapper(
        DefaultExplainer(client, threshold=0.3),
        postprocess=explainer_postprocess,
    ))

    def scorer_preprocess(result):
        if isinstance(result, list):
            result = result[0]
        record = result.record
        record.explanation = result.explanation
        record.extra_examples = record.not_active
        return record

    def scorer_postprocess(result, score_dir):
        name = str(result.record.latent).replace("/", "--")
        with open(score_dir / f"{name}.txt", "wb") as f:
            f.write(orjson.dumps(result.score))

    n_shown = int(acfg.get("num_examples_per_scorer_prompt", 5))
    scorers = []
    for scorer_name in acfg.get("scorers", ["detection", "fuzz"]):
        sdir = scores_path / scorer_name
        sdir.mkdir(parents=True, exist_ok=True)
        if scorer_name == "detection":
            scorer = DetectionScorer(client, n_examples_shown=n_shown,
                                     verbose=False, log_prob=False)
        elif scorer_name == "fuzz":
            scorer = FuzzingScorer(client, n_examples_shown=n_shown,
                                   verbose=False, log_prob=False)
        else:
            raise ValueError(f"unsupported scorer {scorer_name!r}")
        scorers.append(process_wrapper(
            scorer,
            preprocess=scorer_preprocess,
            postprocess=partial(scorer_postprocess, score_dir=sdir),
        ))

    pipeline = Pipeline(dataset, explainer_pipe, Pipe(*scorers))
    # Low concurrency keeps us polite on a shared Azure resource; the client's
    # 429 backoff + min-interval throttle are the real rate-limit guards.
    await pipeline.run(int(acfg.get("max_concurrent", 2)))


def run_score(cfg: dict) -> None:
    asyncio.run(run_score_async(cfg))
    # Summary stats (F1 etc.) via delphi's own analysis.
    try:
        from delphi.log.result_analysis import log_results

        acfg = cfg["autointerp"]
        out_dir = Path(resolve_path(acfg["out_dir"]))
        hookpoints = [hookpoint_name(int(L)) for L in acfg["layers"]]
        log_results(out_dir / "scores", out_dir / "visualize", hookpoints,
                    acfg.get("scorers", ["detection", "fuzz"]))
    except Exception as e:  # plotting deps (plotly) may be absent in the image
        print(f"[delphi] result analysis skipped: {type(e).__name__}: {e}")


# ----------------------------------------------------------------------- main
def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="eval yaml with autointerp: block")
    ap.add_argument("--phase", choices=["cache", "score", "all"], default="all")
    args = ap.parse_args(argv)

    with open(resolve_path(args.config)) as f:
        cfg = yaml.safe_load(f)
    if "autointerp" not in cfg:
        raise SystemExit("config has no autointerp: block")

    if args.phase in ("cache", "all"):
        run_cache(cfg)
    if args.phase in ("score", "all"):
        run_score(cfg)


if __name__ == "__main__":
    main()
