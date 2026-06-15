"""Atomic, resumable checkpoints for multi-(layer,variant) transcoder training.

Layout (see src/training/CHECKPOINT_FORMAT.md for the binding spec)::

    runs/<run_name>/
        norm_scalers.json                  # flat {"<layer>": {"s_in","s_out"}}
        norm_scalers_meta.json
        metrics.jsonl
        LATEST                             # text file: step of newest complete ckpt
        DONE                               # written when the token budget completes
        shared/step_<NNNNNNNN>/
            shared.pt                      # step, tokens, data cursor, RNG states
            norm_scalers.json              # copy (spec: scalers in every checkpoint)
        layer_<L>/<variant_tag>/
            step_<NNNNNNNN>/
                state.safetensors          # weights + threshold/dead buffers, fp32
                optim.pt                   # Adam state + per-unit extras
            state.safetensors              # hardlink/copy of the newest step's file
        layer_<L>/state.safetensors        # only when the run has exactly ONE
                                           # variant: convenience copy for
                                           # src/export/checkpoint_adapter.py

Atomicity: every step directory is materialized as ``<name>.tmp<pid>`` and
renamed into place; ``LATEST`` is written (tmp+rename) only after every part of
the step exists. A checkpoint step is *valid* iff shared/step_N/shared.pt and
every (layer,variant)'s step_N/{state.safetensors,optim.pt} exist.
``find_latest`` prefers LATEST but falls back to scanning, so a crash mid-save
always resumes from the previous complete checkpoint.

Local-NVMe checkpointing (production blocker fix)
-------------------------------------------------
Writing an 80-155 GB checkpoint straight to shared BeeGFS every few minutes,
times 12 concurrent jobs, overloads the filesystem and hangs every job in
uninterruptible I/O wait. To avoid that, ``CheckpointManager`` takes an
optional ``mirror_dir``:

* ``run_dir``     -> the FAST node-local NVMe dir ($LOCAL_JOB_DIR/ckpt/<run>).
                     ALL ``save()`` writes go here. This is cheap, local I/O.
* ``mirror_dir``  -> the DURABLE BeeGFS run dir (runs/<run>). The latest
                     COMPLETE checkpoint is copied here only INFREQUENTLY
                     (on SIGTERM and every ~2h) via ``mirror_latest()``, so
                     the shared FS sees light periodic writes, not a storm.

When ``mirror_dir is None`` the manager behaves exactly as before (single
durable dir) — this is the local-dev / unit-test path.

Resume-on-a-new-node: a requeued job often lands on a DIFFERENT node whose
local NVMe is fresh/empty. ``find_latest()``/``load()`` therefore look at the
local ``run_dir`` first and, if it has no valid checkpoint but ``mirror_dir``
does, COPY the latest mirror checkpoint DOWN into the local ``run_dir`` and
load from there. The mirror lands at the exact BeeGFS paths the export adapter
(src/export/checkpoint_adapter.py) and evals expect:
``runs/<run>/layer_<L>/[<variant>/]state.safetensors``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

UNIT_FILES = ("state.safetensors", "optim.pt")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def _link_or_copy(src: Path, dst: Path) -> None:
    """Atomically point dst at src's content (hardlink if possible)."""
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    if tmp.exists():
        tmp.unlink()
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _copy_tree_atomic(src: Path, dst: Path) -> None:
    """Copy directory tree src -> dst atomically (copy to tmp, then rename).

    Safe if interrupted: the destination is materialized under a tmp name and
    only renamed into place once fully copied, so a kill mid-copy never leaves a
    half-written ``dst``.
    """
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    if dst.exists():
        shutil.rmtree(dst)
    os.replace(tmp, dst)


def _copy_file_atomic(src: Path, dst: Path) -> None:
    """Copy a single file src -> dst atomically (copy to tmp, then rename)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


class CheckpointManager:
    def __init__(
        self,
        run_dir: str | Path,
        unit_keys: list[tuple[int, str]],
        mirror_dir: str | Path | None = None,
    ):
        """unit_keys: [(layer, variant_tag), ...] — every key must be present in
        a step for it to count as complete.

        run_dir:    where save() writes (the FAST node-local NVMe dir in prod).
        mirror_dir: optional DURABLE dir (BeeGFS) the latest complete checkpoint
                    is mirrored to (infrequently) via mirror_latest(); also the
                    fallback source for find_latest()/load() when the local
                    run_dir is empty (requeue on a new node). When None the
                    manager behaves exactly as a single durable dir (tests/dev).
        """
        self.run_dir = Path(run_dir)
        self.unit_keys = list(unit_keys)
        self.mirror_dir = Path(mirror_dir) if mirror_dir is not None else None

    # ------------------------------------------------------------------ paths
    @staticmethod
    def step_name(step: int) -> str:
        return f"step_{step:08d}"

    def unit_dir(self, layer: int, tag: str, base: Path | None = None) -> Path:
        return (base or self.run_dir) / f"layer_{layer}" / tag

    def shared_dir(self, step: int, base: Path | None = None) -> Path:
        return (base or self.run_dir) / "shared" / self.step_name(step)

    # ------------------------------------------------------------------- save
    def save(
        self,
        step: int,
        units: dict[tuple[int, str], tuple[torch.nn.Module, torch.optim.Optimizer, dict]],
        shared: dict,
        *,
        keep_last: int = 2,
        norm_scalers_path: Path | None = None,
    ) -> None:
        """units: {(layer, tag): (transcoder, optimizer, extra_json_dict)}."""
        assert set(units) == set(self.unit_keys), "units must match unit_keys"
        sname = self.step_name(step)

        for (layer, tag), (module, opt, extra) in units.items():
            vdir = self.unit_dir(layer, tag)
            final = vdir / sname
            tmp = vdir / f"{sname}.tmp{os.getpid()}"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            weights = {
                k: v.detach().to("cpu", copy=True).contiguous()
                for k, v in module.weights_state_dict().items()
            }
            save_file(weights, str(tmp / "state.safetensors"))
            torch.save(
                {"optimizer": opt.state_dict(), "extra": dict(extra)},
                tmp / "optim.pt",
            )
            if final.exists():
                shutil.rmtree(final)
            os.replace(tmp, final)

        sdir = self.shared_dir(step)
        tmp = sdir.with_name(sdir.name + f".tmp{os.getpid()}")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        torch.save(shared, tmp / "shared.pt")
        if norm_scalers_path is not None and Path(norm_scalers_path).exists():
            shutil.copy2(norm_scalers_path, tmp / "norm_scalers.json")
        if sdir.exists():
            shutil.rmtree(sdir)
        os.replace(tmp, sdir)

        # All parts in place -> publish.
        _atomic_write_text(self.run_dir / "LATEST", f"{step}\n")

        # Convenience copies for src/export/checkpoint_adapter.py.
        for (layer, tag) in units:
            src = self.unit_dir(layer, tag) / sname / "state.safetensors"
            _link_or_copy(src, self.unit_dir(layer, tag) / "state.safetensors")
        layers = {layer for layer, _ in units}
        if len(units) == len(layers):  # exactly one variant per layer
            for (layer, tag) in units:
                src = self.unit_dir(layer, tag) / sname / "state.safetensors"
                _link_or_copy(src, self.run_dir / f"layer_{layer}" / "state.safetensors")

        self.prune(keep_last)

    # ------------------------------------------------------------------- find
    def _candidate_steps(self, base: Path | None = None) -> list[int]:
        sdir = (base or self.run_dir) / "shared"
        if not sdir.is_dir():
            return []
        steps = []
        for p in sdir.iterdir():
            if p.is_dir() and p.name.startswith("step_") and ".tmp" not in p.name:
                try:
                    steps.append(int(p.name[len("step_"):]))
                except ValueError:
                    pass
        return sorted(steps)

    def is_complete(self, step: int, base: Path | None = None) -> bool:
        if not (self.shared_dir(step, base) / "shared.pt").is_file():
            return False
        sname = self.step_name(step)
        for layer, tag in self.unit_keys:
            d = self.unit_dir(layer, tag, base) / sname
            if not all((d / f).is_file() for f in UNIT_FILES):
                return False
        return True

    def _find_latest_in(self, base: Path) -> int | None:
        latest = base / "LATEST"
        if latest.is_file():
            try:
                step = int(latest.read_text().strip())
                if self.is_complete(step, base):
                    return step
            except ValueError:
                pass
        for step in reversed(self._candidate_steps(base)):
            if self.is_complete(step, base):
                return step
        return None

    def find_latest(self) -> int | None:
        """Latest complete step, preferring the local run_dir.

        On a requeue that landed on a fresh node the local run_dir is empty; if
        a mirror_dir is configured and holds a complete checkpoint, it is copied
        DOWN into the local run_dir here so the subsequent load() reads locally.
        """
        local = self._find_latest_in(self.run_dir)
        if local is not None:
            return local
        if self.mirror_dir is not None:
            mstep = self._find_latest_in(self.mirror_dir)
            if mstep is not None:
                self._pull_from_mirror(mstep)
                # Re-validate after the copy-down (paranoia: never trust a half copy).
                if self.is_complete(mstep, self.run_dir):
                    return mstep
        return None

    def _pull_from_mirror(self, step: int) -> None:
        """Copy the complete checkpoint `step` from mirror_dir down into run_dir
        (the local NVMe), atomically per dir/file, publishing local LATEST last."""
        assert self.mirror_dir is not None
        sname = self.step_name(step)
        for layer, tag in self.unit_keys:
            src = self.unit_dir(layer, tag, self.mirror_dir) / sname
            dst = self.unit_dir(layer, tag) / sname
            dst.parent.mkdir(parents=True, exist_ok=True)
            _copy_tree_atomic(src, dst)
        msrc = self.shared_dir(step, self.mirror_dir)
        mdst = self.shared_dir(step)
        mdst.parent.mkdir(parents=True, exist_ok=True)
        _copy_tree_atomic(msrc, mdst)
        # Publish local LATEST only after every part is in place.
        _atomic_write_text(self.run_dir / "LATEST", f"{step}\n")

    # ------------------------------------------------------------------- load
    def load(
        self,
        step: int,
        units: dict[tuple[int, str], tuple[torch.nn.Module, torch.optim.Optimizer, dict]],
    ) -> tuple[dict, dict[tuple[int, str], dict]]:
        """Restores weights + optimizer state in place. Returns (shared, extras)."""
        assert self.is_complete(step), f"checkpoint step {step} is incomplete"
        sname = self.step_name(step)
        extras: dict[tuple[int, str], dict] = {}
        for (layer, tag), (module, opt, _extra) in units.items():
            d = self.unit_dir(layer, tag) / sname
            module.load_weights_state_dict(load_file(str(d / "state.safetensors")))
            blob = torch.load(d / "optim.pt", map_location="cpu", weights_only=False)
            opt.load_state_dict(blob["optimizer"])
            extras[(layer, tag)] = blob["extra"]
        shared = torch.load(
            self.shared_dir(step) / "shared.pt", map_location="cpu", weights_only=False
        )
        return shared, extras

    # ----------------------------------------------------------------- mirror
    def mirror_latest(self, keep_last: int = 2) -> int | None:
        """Mirror the latest COMPLETE local checkpoint to the durable mirror_dir.

        Copies, atomically (tmp+rename per dir/file), the latest complete step's
        shared/step_N dir and each unit's step_N dir, plus the published
        convenience files the export adapter / evals read directly from the
        BeeGFS run dir:
          * layer_<L>/<variant>/state.safetensors          (always)
          * layer_<L>/state.safetensors                     (single-variant runs)
        The mirror LATEST text file is written LAST, so an interrupted mirror
        never leaves mirror LATEST pointing at an incomplete copy — find_latest()
        on the mirror then falls back to the previous complete mirrored step.
        Old mirror steps beyond keep_last are pruned. No-op (returns step) if
        mirror_dir is None.

        Returns the mirrored step, or None if there is nothing complete to
        mirror.
        """
        step = self._find_latest_in(self.run_dir)
        if step is None:
            return None
        if self.mirror_dir is None:
            return step  # single durable dir: already where it needs to be.

        sname = self.step_name(step)
        layers = {layer for layer, _ in self.unit_keys}
        single_variant = len(self.unit_keys) == len(layers)

        # 1. Per-unit step dir + published state.safetensors convenience copies.
        for layer, tag in self.unit_keys:
            src_step = self.unit_dir(layer, tag) / sname
            dst_step = self.unit_dir(layer, tag, self.mirror_dir) / sname
            dst_step.parent.mkdir(parents=True, exist_ok=True)
            _copy_tree_atomic(src_step, dst_step)
            _copy_file_atomic(
                src_step / "state.safetensors",
                self.unit_dir(layer, tag, self.mirror_dir) / "state.safetensors",
            )
        if single_variant:
            for layer, tag in self.unit_keys:
                src = self.unit_dir(layer, tag) / sname / "state.safetensors"
                _copy_file_atomic(
                    src, self.mirror_dir / f"layer_{layer}" / "state.safetensors"
                )

        # 2. shared/step_N (carries shared.pt + the norm_scalers.json copy).
        dst_shared = self.shared_dir(step, self.mirror_dir)
        dst_shared.parent.mkdir(parents=True, exist_ok=True)
        _copy_tree_atomic(self.shared_dir(step), dst_shared)

        # 3. Publish mirror LATEST last, then prune old mirror steps.
        _atomic_write_text(self.mirror_dir / "LATEST", f"{step}\n")
        self._prune_in(self.mirror_dir, keep_last)
        return step

    # ------------------------------------------------------------------ prune
    def prune(self, keep_last: int) -> None:
        self._prune_in(self.run_dir, keep_last)

    def _prune_in(self, base: Path, keep_last: int) -> None:
        if keep_last <= 0:
            return
        complete = [s for s in self._candidate_steps(base) if self.is_complete(s, base)]
        for step in complete[:-keep_last]:
            sname = self.step_name(step)
            shutil.rmtree(self.shared_dir(step, base), ignore_errors=True)
            for layer, tag in self.unit_keys:
                shutil.rmtree(self.unit_dir(layer, tag, base) / sname, ignore_errors=True)
