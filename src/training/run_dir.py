"""Print the resolved run directory for a config (used by jobs/prod.sbatch).

    python -m src.training.run_dir --config configs/prod_group03.yaml

prints the absolute run dir path on stdout (and nothing else), so shell
scripts can check for <run_dir>/DONE.
"""

from __future__ import annotations

import argparse
import sys

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    print(cfg.run_dir.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
