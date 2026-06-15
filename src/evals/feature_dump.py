"""Human-readable dump of top-activating text examples per transcoder feature.

This eval answers ONE question, with NO API calls / NO autointerp / NO network:
"Are the transcoder's features interpretable when you eyeball their top-activating
contexts?" It produces a markdown file per transcoder where, for a sample of live
latents, you can read the highest-activating text windows with the firing token
marked in «double angle brackets».

Pipeline (GPU, run via SLURM — needs the frozen 70B):
  1. Load the truncated frozen model at the config's layer (one layer per run).
  2. Stream ~n_tokens of eval data. Per batch, capture raw mlp_in [B,S,d] ONCE at
     the layer (reusing src/evals/ce_recovery.capture_layer_io exactly as that
     module does), flatten to [N,d], and encode it through EACH configured
     transcoder with mode="batchtopk" (matches training-time top-k selection, the
     semantics under which the features were learned — see transcoders.py).
  3. For each transcoder, track the top n_examples activating occurrences of each
     SAMPLED latent as lightweight (value, global_row, position) tuples in a
     per-latent min-heap. No text is stored during streaming (bounded memory).
  4. After streaming, re-fetch each top example's token row from the reader's
     memmap by global row index, decode a ±ctx window with the tokenizer, mark the
     firing token, and write one markdown file per transcoder + a summary.txt.

LIVENESS SAMPLING (step before streaming): to spend the example budget on latents
that actually fire, we do a short WARMUP pass over the first `liveness_warmup_tokens`
tokens, encode a random candidate set of `n_candidates` latents, and keep the first
`n_latents` that fired at least once during warmup. We report how many candidates
were dead. If fewer than n_latents candidates fired, we keep what we have (and the
header records the shortfall). The warmup cursor is consumed from the SAME reader,
so the main streaming pass continues from after the warmup region (top examples are
collected over the post-warmup stream; this is fine — warmup only selects WHICH
latents to watch, not the examples).

    python -m src.evals.feature_dump --config configs/dump_l30.yaml
"""

from __future__ import annotations

import argparse
import heapq
import os
import sys
import time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.evals.ce_recovery import capture_layer_io, load_model, resolve_path  # noqa: E402
from src.evals.reader import EvalShardReader  # noqa: E402
from src.evals.transcoders import EvalTranscoder  # noqa: E402


# --------------------------------------------------------------- top-k tracker
class TopKTracker:
    """Tracks the top-k activating occurrences of each watched latent.

    Pure logic, no torch dependency: fed plain Python/NumPy values in chunks so
    it is unit-testable on CPU without a GPU. For each watched latent it keeps a
    min-heap of at most `k` examples; an example is (value, global_row, position).
    The heap key is `value` so the smallest kept activation is heap[0] and can be
    evicted in O(log k) when a larger one arrives. A monotonically increasing
    sequence counter is used as a tiebreaker so heap comparisons never fall back
    to comparing the payload (and ties are broken deterministically, keeping the
    earliest-seen example when values are equal).

    `latent_ids` are the GLOBAL feature indices being watched; `update` is given
    a chunk's activation columns for exactly those latents (shape [n_rows, n_watched],
    column j corresponds to latent_ids[j]) plus the chunk's per-row global_row and
    position arrays. Only entries with value > 0 are considered (a feature that
    did not fire contributes nothing).
    """

    def __init__(self, latent_ids, k: int):
        self.latent_ids = list(int(i) for i in latent_ids)
        self.k = int(k)
        self._col = {lid: j for j, lid in enumerate(self.latent_ids)}
        # latent_id -> list used as a min-heap of (value, seq, global_row, position)
        self.heaps = {lid: [] for lid in self.latent_ids}
        self.fire_counts = {lid: 0 for lid in self.latent_ids}
        self.max_act = {lid: 0.0 for lid in self.latent_ids}
        self._seq = 0

    def update(self, acts2d, global_rows, positions) -> None:
        """acts2d: [n_rows, n_watched] activations (column order == latent_ids).
        global_rows, positions: length-n_rows sequences (ints)."""
        n_rows = len(global_rows)
        for j, lid in enumerate(self.latent_ids):
            heap = self.heaps[lid]
            for r in range(n_rows):
                v = float(acts2d[r][j])
                if v <= 0.0:
                    continue
                self.fire_counts[lid] += 1
                if v > self.max_act[lid]:
                    self.max_act[lid] = v
                item = (v, self._seq, int(global_rows[r]), int(positions[r]))
                self._seq += 1
                if len(heap) < self.k:
                    heapq.heappush(heap, item)
                elif v > heap[0][0]:
                    heapq.heapreplace(heap, item)

    def top_examples(self, lid):
        """Return [(value, global_row, position), ...] for latent `lid`, sorted
        by descending activation."""
        items = sorted(self.heaps[lid], key=lambda it: (-it[0], it[1]))
        return [(v, row, pos) for (v, _seq, row, pos) in items]


def sample_candidate_latents(d_features: int, n_candidates: int, seed: int):
    """Deterministic random sample of distinct latent indices (no torch needed)."""
    import random

    rng = random.Random(seed)
    n = min(int(n_candidates), int(d_features))
    return sorted(rng.sample(range(int(d_features)), n))


# --------------------------------------------------------------------- liveness
def find_live_latents(tc, reader, candidates, n_latents, layer, decoder_layers,
                      model, warmup_tokens, batch_seqs):
    """Warmup pass: encode `candidates` over ~warmup_tokens; return (live, n_dead)
    where `live` is the first n_latents candidates that ever fired."""
    import torch

    cand = torch.tensor(candidates, device=tc.device, dtype=torch.long)
    fired = torch.zeros(len(candidates), dtype=torch.bool, device=tc.device)
    embed_device = model.get_input_embeddings().weight.device
    seen = 0
    while seen < warmup_tokens:
        batch = reader.next_batch(batch_seqs)
        if batch is None:
            break
        input_ids = torch.from_numpy(batch).to(embed_device)
        B, S = input_ids.shape
        with torch.no_grad(), capture_layer_io(decoder_layers, [layer]) as cap:
            try:
                model(input_ids=input_ids, use_cache=False)
            except _stop_forward_exc():
                pass
        x = cap[layer]["in"].reshape(-1, cap[layer]["in"].shape[-1])
        acts = tc._acts_chunk(x.to(tc.device, tc.dtype), "batchtopk")  # [N, d_f]
        fired |= (acts[:, cand] > 0).any(dim=0)
        seen += B * S
    live_mask = fired.cpu().tolist()
    live = [c for c, f in zip(candidates, live_mask) if f]
    n_dead = len(candidates) - len(live)
    return live[:n_latents], n_dead, len(live)


def _stop_forward_exc():
    """The StopForward exception type if the harvester is importable, else a
    sentinel that is never raised (the truncated model has no early-stop hook
    here, so a full forward through the truncated stack is expected)."""
    try:
        from src.training.model_harvest import StopForward
        return StopForward
    except Exception:  # pragma: no cover
        class _Never(Exception):
            pass
        return _Never


# --------------------------------------------------------------------- streaming
def stream_top_examples(trackers, tcs, reader, layer, decoder_layers, model,
                        n_tokens, batch_seqs):
    """Single pass: capture mlp_in once per batch, encode through each transcoder,
    feed each tracker its watched-latent columns + (global_row, position)."""
    import torch

    embed_device = model.get_input_embeddings().weight.device
    n_done = 0
    t0 = time.time()
    while n_done < n_tokens:
        # Row range for THIS batch (reader cursor is at the next row to read).
        start_row = reader.global_row
        batch = reader.next_batch(batch_seqs)
        if batch is None:
            print(f"[feature_dump] data exhausted at {n_done} tokens", flush=True)
            break
        input_ids = torch.from_numpy(batch).to(embed_device)
        B, S = input_ids.shape
        rows = [start_row + b for b in range(B)]
        # global_row / position aligned to the flattened [B*S, d] order (row-major).
        flat_rows = [rows[b] for b in range(B) for _ in range(S)]
        flat_pos = [s for _b in range(B) for s in range(S)]

        with torch.no_grad(), capture_layer_io(decoder_layers, [layer]) as cap:
            try:
                model(input_ids=input_ids, use_cache=False)
            except _stop_forward_exc():
                pass
        x = cap[layer]["in"].reshape(-1, cap[layer]["in"].shape[-1])

        for name, tc in tcs.items():
            tracker = trackers[name]
            cand = torch.tensor(tracker.latent_ids, device=tc.device, dtype=torch.long)
            acts = tc._acts_chunk(x.to(tc.device, tc.dtype), "batchtopk")
            cols = acts[:, cand].float().cpu().numpy()  # [N, n_watched]
            tracker.update(cols, flat_rows, flat_pos)
            del acts, cols

        n_done += B * S
        rate = n_done / max(time.time() - t0, 1e-9)
        print(f"[feature_dump] {n_done:_}/{n_tokens:_} tokens ({rate:,.0f} tok/s)",
              flush=True)
    return n_done


# --------------------------------------------------------------------- rendering
def render_window(tokenizer, token_row, position, ctx):
    """Decode a ±ctx window of token_row around `position`, marking the firing
    token with «...». Returns a one-line string."""
    n = len(token_row)
    lo = max(0, position - ctx)
    hi = min(n, position + ctx + 1)
    before = tokenizer.decode(token_row[lo:position], skip_special_tokens=False)
    fired = tokenizer.decode(token_row[position:position + 1], skip_special_tokens=False)
    after = tokenizer.decode(token_row[position + 1:hi], skip_special_tokens=False)
    text = f"{before}«{fired}»{after}"
    # Collapse newlines so each example stays on one quoted line.
    return text.replace("\n", "\\n").strip()


def write_dump(out_dir, name, tc, layer, tracker, n_sampled, n_dead,
               reader, tokenizer, n_examples, ctx):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.md")
    variant = "batchtopk"
    lines = []
    lines.append(f"# Feature dump: {name}")
    lines.append("")
    lines.append(f"- layer: {layer}")
    lines.append(f"- activation mode: {variant} (training-time top-k selection)")
    lines.append(f"- width (d_features): {tc.d_features}")
    lines.append(f"- d_model: {tc.d_model}")
    lines.append(f"- latents sampled: {n_sampled} live  ({n_dead} candidates dead)")
    lines.append(f"- examples per latent: {n_examples}, context window: ±{ctx} tokens")
    lines.append("")

    # Cache decoded rows: many examples may share a global_row.
    row_cache: dict[int, list[int]] = {}

    def get_row(global_row: int):
        if global_row not in row_cache:
            shard_idx, row_idx = _row_to_shard(reader, global_row)
            mm = reader._mmap(shard_idx)
            row_cache[global_row] = mm[row_idx].astype("int64").tolist()
        return row_cache[global_row]

    for lid in tracker.latent_ids:
        examples = tracker.top_examples(lid)
        max_act = tracker.max_act[lid]
        fired = tracker.fire_counts[lid]
        lines.append(f"### latent {lid} (max act {max_act:.2f}, fired {fired} times)")
        if not examples:
            lines.append("_(no firing examples captured)_")
            lines.append("")
            continue
        for value, global_row, position in examples[:n_examples]:
            token_row = get_row(global_row)
            window = render_window(tokenizer, token_row, position, ctx)
            lines.append(f"- act {value:.2f} [row {global_row} pos {position}]: "
                         f"`{window}`")
        lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def _row_to_shard(reader, global_row: int):
    """(shard_idx, row_idx) for an arbitrary global row (reader.shard_pos is for
    the live cursor only)."""
    import numpy as np

    shard_idx = int(np.searchsorted(reader.shard_offsets, global_row, side="right") - 1)
    shard_idx = min(shard_idx, len(reader.shard_rows) - 1)
    return shard_idx, global_row - int(reader.shard_offsets[shard_idx])


# --------------------------------------------------------------------- main
def main(argv=None):
    import yaml

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--n_tokens", type=int, default=None)
    args = ap.parse_args(argv)

    with open(resolve_path(args.config)) as f:
        cfg = yaml.safe_load(f)

    layer = int(cfg["layer"])
    n_tokens = int(args.n_tokens or cfg.get("n_tokens", 3_000_000))
    n_latents = int(cfg.get("n_latents", 50))
    n_examples = int(cfg.get("n_examples", 12))
    ctx = int(cfg.get("ctx", 15))
    n_candidates = int(cfg.get("n_candidates", 400))
    warmup_tokens = int(cfg.get("liveness_warmup_tokens", 200_000))
    seed = int(cfg.get("seed", 0))
    batch_seqs = int(cfg["data"].get("batch_seqs", 8))
    out_dir = resolve_path(cfg.get("out_dir", f"runs/feature_dump/{layer}"))

    print(f"[feature_dump] loading model from {cfg['model']['path']} ...", flush=True)
    model = load_model(cfg)
    decoder_layers = model.model.layers if hasattr(model, "model") else model.layers
    assert layer < len(decoder_layers), (layer, len(decoder_layers))

    # tokenizer from the local model dir
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(resolve_path(cfg["model"]["path"]))

    import torch
    tc_dtype = getattr(torch, cfg.get("tc_dtype", "bfloat16"))
    chunk = int(cfg.get("batchtopk_chunk_tokens", 8192))

    # Build all transcoders for this layer (they share the captured mlp_in).
    tcs = {}
    for spec in cfg["transcoders"]:
        assert int(spec["layer"]) == layer, (
            f"transcoder {spec['name']} layer {spec['layer']} != config layer {layer}")
        device = next(decoder_layers[layer].mlp.parameters()).device
        tcs[spec["name"]] = EvalTranscoder.from_run_dir(
            resolve_path(spec["run_dir"]), layer, variant=spec.get("variant"),
            chunk_tokens=chunk, device=device, dtype=tc_dtype,
        )
    print(f"[feature_dump] layer={layer} transcoders={list(tcs)}", flush=True)

    # ---- liveness warmup (per transcoder; each may sample different latents) ----
    reader = EvalShardReader(
        resolve_path(cfg["data"]["tokenized_dir"]),
        seq_len=cfg["data"].get("seq_len"),
        start_row=int(cfg["data"].get("start_row", 0)),
    )
    trackers = {}
    live_info = {}
    for name, tc in tcs.items():
        candidates = sample_candidate_latents(tc.d_features, n_candidates, seed)
        # Rewind reader to a fixed warmup region for each transcoder so they all
        # use the same warmup tokens (selection is the only thing warmup affects).
        reader.global_row = int(cfg["data"].get("start_row", 0))
        live, n_dead, n_live_total = find_live_latents(
            tc, reader, candidates, n_latents, layer, decoder_layers, model,
            warmup_tokens, batch_seqs)
        trackers[name] = TopKTracker(live, n_examples)
        live_info[name] = (len(live), n_dead, n_live_total)
        print(f"[feature_dump] {name}: {len(live)} live latents kept, "
              f"{n_dead}/{len(candidates)} candidates dead", flush=True)

    # ---- main streaming pass (starts after the warmup region) ----
    stream_top_examples(trackers, tcs, reader, layer, decoder_layers, model,
                        n_tokens, batch_seqs)

    # ---- render ----
    os.makedirs(out_dir, exist_ok=True)
    summary = ["feature_dump summary", f"layer: {layer}", f"n_tokens: {n_tokens}", ""]
    for name, tc in tcs.items():
        n_sampled, n_dead, _ = live_info[name]
        path = write_dump(out_dir, name, tc, layer, trackers[name], n_sampled,
                          n_dead, reader, tokenizer, n_examples, ctx)
        summary.append(f"{name}: {n_sampled} latents sampled, {n_dead} dead "
                       f"candidates -> {path}")
        print(f"[feature_dump] wrote {path}", flush=True)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(summary) + "\n")
    print(f"[feature_dump] wrote {os.path.join(out_dir, 'summary.txt')}", flush=True)


if __name__ == "__main__":
    main()
