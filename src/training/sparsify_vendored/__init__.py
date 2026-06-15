# Vendored components from EleutherAI/sparsify (https://github.com/EleutherAI/sparsify)
# MIT License, Copyright (c) 2024 EleutherAI. See sparsify_vendored/LICENSE.
#
# Files:
#   fused_encoder.py  - per-token TopK encoder with memory-efficient backward
#                       (used for the AuxK dead-latent top-k path and as reference)
#   xformers.py       - Triton sparse embedding-bag decoder kernel (Meta/EleutherAI)
#   decode.py         - eager/triton sparse decoder dispatch (extracted from
#                       sparsify/utils.py)
from .decode import decoder_impl, eager_decode
from .fused_encoder import EncoderOutput, fused_encoder

__all__ = ["decoder_impl", "eager_decode", "fused_encoder", "EncoderOutput"]
