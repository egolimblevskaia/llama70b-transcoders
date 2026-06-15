"""aggregate.py: flattening, CSV, markdown table, plot generation (CPU)."""

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from src.evals.aggregate import (  # noqa: E402
    flatten,
    load_rows,
    markdown_table,
    write_csv,
    write_plots,
)


def fake_results(run_name="r1", layers=(0, 1), variants=("a",)):
    return {
        "run_name": run_name,
        "n_tokens": 1000,
        "ce_clean": 2.0,
        "layers": {
            str(L): {
                "ce_ablate": 4.0,
                "variants": {
                    v: {
                        m: {
                            "ce_patched": 2.5, "ce_recovered": 0.75,
                            "fvu": 0.2, "mse": 1.0, "l0": 32.0,
                            "dead_frac": 0.01, "never_fired_frac": 0.005,
                        } for m in ("jumprelu", "batchtopk")
                    } for v in variants
                },
            } for L in layers
        },
    }


def test_flatten():
    rows = flatten(fake_results())
    assert len(rows) == 2 * 1 * 2  # layers x variants x modes
    r = next(r for r in rows if r["layer"] == 1 and r["mode"] == "jumprelu")
    assert r["ce_recovered"] == 0.75 and r["ce_ablate"] == 4.0
    assert r["run_name"] == "r1"


def test_load_rows_and_csv(tmp_path):
    with open(tmp_path / "r1.json", "w") as f:
        json.dump(fake_results(), f)
    with open(tmp_path / "broken.json", "w") as f:
        f.write("{not json")
    rows = load_rows(str(tmp_path))
    assert len(rows) == 4  # broken file skipped

    csv_path = str(tmp_path / "agg.csv")
    write_csv(rows, csv_path)
    with open(csv_path) as f:
        got = list(csv.DictReader(f))
    assert len(got) == 4
    assert got[0]["variant"] == "a"


def test_markdown_table():
    rows = flatten(fake_results(layers=(0,)))
    md = markdown_table(rows)
    lines = md.splitlines()
    assert lines[0].startswith("| layer | CE recovered")
    assert "| 0 | 0.7500 | 0.2000 | 32.0 | 32.0 | 1.00 |" in md


def test_write_plots(tmp_path):
    pytest.importorskip("matplotlib")
    rows = flatten(fake_results(layers=(0, 1, 2)))
    written = write_plots(rows, str(tmp_path / "plots"))
    assert len(written) == 4
    for p in written:
        assert os.path.getsize(p) > 0
