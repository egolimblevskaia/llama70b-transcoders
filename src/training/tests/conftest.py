# Force the eager sparse-decoder path: the vendored triton kernel imports fine
# in the train image but cannot run on CPU. Must be set before src.training
# modules are imported (conftest is imported first by pytest).
import os

os.environ.setdefault("SPARSIFY_DISABLE_TRITON", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
