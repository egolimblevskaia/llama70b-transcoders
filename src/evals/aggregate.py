"""Aggregate ce_recovery JSON results into a CSV + per-layer plots.

Scans <evals_dir>/*.json (output of src.evals.ce_recovery), flattens to one row
per (run, layer, variant, mode), writes:

    <evals_dir>/aggregate.csv
    <evals_dir>/plots/<metric>_vs_layer.png   (one line per variant/mode)

Also prints a markdown eval table suitable for the exported repo README
(matches the EVAL_TABLE_PLACEHOLDER columns in src/export/export.py).

Usage:
    python -m src.evals.aggregate [--evals_dir runs/evals] [--modes jumprelu]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

FIELDS = [
    "run_name", "layer", "variant", "mode", "n_tokens",
    "ce_clean", "ce_ablate", "ce_patched", "ce_recovered",
    "fvu", "mse", "l0", "dead_frac", "never_fired_frac",
]
PLOT_METRICS = ["ce_recovered", "fvu", "l0", "dead_frac"]


def flatten(results: dict) -> list[dict]:
    rows = []
    for layer_s, ld in results.get("layers", {}).items():
        for vname, vd in ld["variants"].items():
            for mode, md in vd.items():
                rows.append({
                    "run_name": results.get("run_name", "?"),
                    "layer": int(layer_s),
                    "variant": vname,
                    "mode": mode,
                    "n_tokens": results.get("n_tokens"),
                    "ce_clean": results.get("ce_clean"),
                    "ce_ablate": ld.get("ce_ablate"),
                    **{k: md.get(k) for k in (
                        "ce_patched", "ce_recovered", "fvu", "mse", "l0",
                        "dead_frac", "never_fired_frac")},
                })
    return rows


def load_rows(evals_dir: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(evals_dir, "*.json"))):
        try:
            with open(path) as f:
                rows.extend(flatten(json.load(f)))
        except (json.JSONDecodeError, KeyError) as e:
            print(f"[aggregate] skipping {path}: {e}")
    return rows


def write_csv(rows: list[dict], path: str) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["variant"], r["mode"], r["layer"])):
            w.writerow(r)


def write_plots(rows: list[dict], plot_dir: str, modes=None) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(plot_dir, exist_ok=True)
    series: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        if modes and r["mode"] not in modes:
            continue
        series.setdefault((r["variant"], r["mode"]), []).append(r)

    written = []
    for metric in PLOT_METRICS:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for (variant, mode), rs in sorted(series.items()):
            rs = sorted(rs, key=lambda r: r["layer"])
            xs = [r["layer"] for r in rs]
            ys = [r[metric] for r in rs]
            ax.plot(xs, ys, marker="o", ms=3, lw=1,
                    label=f"{variant} ({mode})")
        ax.set_xlabel("layer")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} vs layer")
        if metric in ("ce_recovered", "fvu", "dead_frac"):
            ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        out = os.path.join(plot_dir, f"{metric}_vs_layer.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        written.append(out)
    return written


def markdown_table(rows: list[dict], mode: str = "jumprelu") -> str:
    """Eval table for the export README (one row per layer per variant)."""
    by_key: dict[tuple[int, str], dict] = {}
    for r in rows:
        by_key[(r["layer"], r["variant"], r["mode"])] = r
    lines = ["| layer | CE recovered | FVU | L0 (JumpReLU) | L0 (BatchTopK) | dead % |",
             "|---|---|---|---|---|---|"]
    layers = sorted({r["layer"] for r in rows})
    variants = sorted({r["variant"] for r in rows})
    for L in layers:
        for v in variants:
            jr = by_key.get((L, v, "jumprelu"))
            bt = by_key.get((L, v, "batchtopk"))
            base = jr or bt
            if base is None:
                continue
            def fmt(x, p=4):
                return f"{x:.{p}f}" if isinstance(x, (int, float)) else "-"
            lines.append(
                f"| {L} | {fmt(base['ce_recovered'])} | {fmt(base['fvu'])} | "
                f"{fmt(jr['l0'], 1) if jr else '-'} | {fmt(bt['l0'], 1) if bt else '-'} | "
                f"{fmt(100 * base['dead_frac'], 2)} |"
            )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evals_dir", default="runs/evals")
    ap.add_argument("--modes", default=None,
                    help="comma list of modes to plot (default: all)")
    args = ap.parse_args(argv)

    evals_dir = args.evals_dir if os.path.isabs(args.evals_dir) else \
        os.path.join(_PROJECT_ROOT, args.evals_dir)
    rows = load_rows(evals_dir)
    if not rows:
        print(f"[aggregate] no result JSONs in {evals_dir}")
        return

    csv_path = os.path.join(evals_dir, "aggregate.csv")
    write_csv(rows, csv_path)
    print(f"[aggregate] wrote {csv_path} ({len(rows)} rows)")

    modes = args.modes.split(",") if args.modes else None
    for p in write_plots(rows, os.path.join(evals_dir, "plots"), modes):
        print(f"[aggregate] wrote {p}")

    print("\nMarkdown eval table (jumprelu mode):\n")
    print(markdown_table(rows))


if __name__ == "__main__":
    main()
