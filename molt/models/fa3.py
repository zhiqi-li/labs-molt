# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FlashAttention-3 (``flash_attn_3``, Hopper) for the two CP attention paths.

* ``install_cp_ring_fa3`` (``MOLT_CP_SDPA_BACKEND=fa3``): torch's round-robin CP ring runs its per-chunk
  ``aten._scaled_dot_product_flash_attention`` (+ backward) through FA3. Only the ring's kernel table is
  changed; every other flash-SDPA user (e.g. the ViT) keeps the stock kernel.
* ``install_blockdiag_fa3`` (``MOLT_BLOCKDIAG_ATTN_BACKEND=fa3``): AutoModel's block-diagonal varlen CP kernel
  runs one FA3 varlen call (FA3 handles the bottom-right-causal ``K > Q`` boundary segment natively).

Calls whose head_dim/dtype the loaded FA3 build was not compiled for go to the original kernel. The build must
expose ``flash_attn_interface`` (e.g. ``PYTHONPATH=.../fa3_sm90/site``).
"""

from __future__ import annotations

import os

import torch

_RING_INSTALLED = False
_BLOCKDIAG_INSTALLED = False


def _fa3_head_dims() -> tuple[int, ...]:
    return tuple(int(x) for x in os.environ.get("MOLT_FA3_HEAD_DIMS", "256").split(","))


def _fa3_ok(q: torch.Tensor) -> bool:
    return q.dtype == torch.bfloat16 and q.shape[-1] in _fa3_head_dims()


def install_cp_ring_fa3() -> None:
    global _RING_INSTALLED
    if _RING_INSTALLED:
        return
    import torch.distributed.tensor.experimental._context_parallel._attention as ring
    from torch.nn.attention import _fa3

    _fa3._fa3_import_module("flash_attn_interface")
    aten = torch.ops.aten
    fwd_impl = _fa3._fa3_scaled_dot_product_flash_attention_forward_impl_default
    bwd_impl = _fa3._fa3_scaled_dot_product_flash_attention_backward_impl

    def fwd_op(query, key, value, dropout_p=0.0, is_causal=False, return_debug_mask=False, *, scale=None):
        if _fa3_ok(query):
            return fwd_impl(query, key, value, dropout_p, is_causal, return_debug_mask, scale=scale)
        return aten._scaled_dot_product_flash_attention(
            query, key, value, dropout_p, is_causal, return_debug_mask, scale=scale
        )

    def bwd_op(grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p,
               is_causal, philox_seed, philox_offset, *, scale=None):
        args = (grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p,
                is_causal, philox_seed, philox_offset)
        if _fa3_ok(query):
            return bwd_impl(*args, scale=scale)
        return aten._scaled_dot_product_flash_attention_backward.default(*args, scale=scale)

    def ring_fwd(mesh, query, key, value, dropout_p=0.0, is_causal=False, return_debug_mask=False, *, scale=None):
        if return_debug_mask:
            raise NotImplementedError("return_debug_mask is not supported")
        return ring._templated_ring_attention(
            mesh.get_group(), 2, fwd_op, query=query, key=key, value=value, is_causal=is_causal,
            dropout_p=dropout_p, scale=scale,
        )

    def ring_bwd(mesh, grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p,
                 is_causal, philox_seed, philox_offset, *, scale=None):
        return ring._templated_ring_attention_backward(
            mesh.get_group(), 2, bwd_op, grad_out=grad_out, grad_out_name="grad_out", query=query, key=key,
            value=value, out=out, logsumexp=logsumexp, is_causal=is_causal, cum_seq_q=cum_seq_q,
            cum_seq_k=cum_seq_k, max_q=max_q, max_k=max_k, dropout_p=dropout_p, philox_seed=philox_seed,
            philox_offset=philox_offset, scale=scale,
        )

    ring._scaled_dot_product_ring_flash_attention = ring_fwd
    ring._scaled_dot_product_ring_flash_attention_backward = ring_bwd
    _RING_INSTALLED = True


def install_blockdiag_fa3() -> None:
    global _BLOCKDIAG_INSTALLED
    if _BLOCKDIAG_INSTALLED:
        return
    import flash_attn_interface as fa3
    from nemo_automodel.components.distributed.blockdiag_cp import kernels

    orig = kernels._flash_varlen_with_long_prefix_guard

    def fa3_varlen(q_packed, k_packed, v_packed, *, cu_q, cu_k, max_q, max_k, local_query_len, scale, dropout_p,
                   meta):
        if dropout_p != 0.0 or not _fa3_ok(q_packed):
            return orig(q_packed, k_packed, v_packed, cu_q=cu_q, cu_k=cu_k, max_q=max_q, max_k=max_k,
                        local_query_len=local_query_len, scale=scale, dropout_p=dropout_p, meta=meta)
        out = fa3.flash_attn_varlen_func(
            q_packed, k_packed, v_packed, cu_q, cu_k, max_q, max_k, softmax_scale=scale, causal=True,
            deterministic=kernels._CP_FLASH_DETERMINISTIC,
        )
        if not used[0]:
            used[0] = True
            print(f"[FA3] block-diagonal varlen attention on FA3: q={tuple(q_packed.shape)} "
                  f"segments={cu_q.numel() - 1}", flush=True)
        return out[0] if isinstance(out, tuple) else out

    used = [False]

    kernels._flash_varlen_with_long_prefix_guard = fa3_varlen
    _BLOCKDIAG_INSTALLED = True


def attention_save_ops() -> set:
    """Attention kernels whose outputs selective AC saves (MOLT_SAC_SAVE_ATTN=1) instead of recomputing."""
    aten = torch.ops.aten
    ops = {
        aten._scaled_dot_product_flash_attention.default,
        aten._scaled_dot_product_cudnn_attention.default,
        aten._scaled_dot_product_efficient_attention.default,
    }
    for ns, name in (("flash_attn_3", "_flash_attn_forward"), ("flash_attn", "_flash_attn_varlen_forward"),
                     ("flash_attn", "_flash_attn_forward")):
        packet = getattr(getattr(torch.ops, ns), name, None) if hasattr(torch.ops, ns) else None
        if packet is not None:
            ops.add(packet.default)
    return ops
