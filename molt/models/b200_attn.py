# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""B200 SM100 cuDNN attention optimizations for packed VLM (blockdiag CP and CP=1).

On Blackwell SM100 (B200, cuDNN 9.24), PyTorch's cuDNN SDPA backend runs head_dim=256
causal attention at ~1,024 TF/s (1,560 TF/s fwd, 892 TF/s bwd), vs ~322 TF/s for FA2
(3.18x faster), while TE's THD varlen cuDNN graph fails NVRTC compilation at hd=256.

Two opt-in hooks:
1. ``install_blockdiag_cudnn()`` (``MOLT_BLOCKDIAG_ATTN_BACKEND=cudnn``): routes AutoModel's
   block-diagonal CP varlen kernel per document to cuDNN SDPA (symmetric K==Q segments)
   and falls back to exact flash_attn_func only for a single left-halo boundary segment
   where K > Q (or uses exact 2-piece cuDNN LSE merge when MOLT_BLOCKDIAG_CUDNN_HALO=1).
2. ``cp1_vlm_pack_context(doc_lens)`` + ``install_cp1_vlm_pack_attn(model)``
   (``MOLT_VLM_CP1_PACK=1``): allows packed multi-sample VLM batches at cp_size=1 by
   running each packed document through cuDNN SDPA while AutoModel's GatedDeltaNet uses
   its native ``_packed_seq_ids`` varlen FLA path.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Sequence

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_BLOCKDIAG_CUDNN_INSTALLED = False
_CP1_PACK_DOCS: tuple[int, ...] | None = None
_META_CU_CACHE: dict[int, tuple[list[int], list[int]]] = {}


def _cudnn_causal_sdpa(q_thd: torch.Tensor, k_thd: torch.Tensor, v_thd: torch.Tensor, scale) -> torch.Tensor:
    """Single-document causal attention via cuDNN SDPA. Inputs are [L, H, D]; returns [L, Hq, D]."""
    # [1, H, L, D]
    q = q_thd.transpose(0, 1).unsqueeze(0)
    k = k_thd.transpose(0, 1).unsqueeze(0)
    v = v_thd.transpose(0, 1).unsqueeze(0)
    enable_gqa = q.shape[1] != k.shape[1]
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION], set_priority=True):
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
    return out.squeeze(0).transpose(0, 1)


def _get_host_cu(meta: dict, cu_q: torch.Tensor, cu_k: torch.Tensor) -> tuple[list[int], list[int]]:
    key = id(meta)
    cached = _META_CU_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_META_CU_CACHE) > 32:
        _META_CU_CACHE.clear()
    pair = (cu_q.tolist(), cu_k.tolist())
    _META_CU_CACHE[key] = pair
    return pair


def install_blockdiag_cudnn() -> None:
    """Patch AutoModel's blockdiag_cp varlen dispatch to run per-doc cuDNN SDPA on SM100."""
    global _BLOCKDIAG_CUDNN_INSTALLED
    if _BLOCKDIAG_CUDNN_INSTALLED:
        return
    from flash_attn import flash_attn_func
    from nemo_automodel.components.distributed.blockdiag_cp import kernels

    orig = kernels._flash_varlen_with_long_prefix_guard

    def cudnn_varlen(
        q_packed,
        k_packed,
        v_packed,
        *,
        cu_q,
        cu_k,
        max_q,
        max_k,
        local_query_len,
        scale,
        dropout_p,
        meta,
    ):
        if dropout_p != 0.0 or q_packed.dtype != torch.bfloat16:
            return orig(
                q_packed,
                k_packed,
                v_packed,
                cu_q=cu_q,
                cu_k=cu_k,
                max_q=max_q,
                max_k=max_k,
                local_query_len=local_query_len,
                scale=scale,
                dropout_p=dropout_p,
                meta=meta,
            )
        cu_q_list, cu_k_list = _get_host_cu(meta, cu_q, cu_k)
        n_docs = len(cu_q_list) - 1
        if n_docs == 1 and cu_q_list[1] == cu_k_list[1]:
            return _cudnn_causal_sdpa(q_packed[: cu_q_list[1]], k_packed[: cu_k_list[1]], v_packed[: cu_k_list[1]], scale)

        outs = []
        for i in range(n_docs):
            qs, qe = cu_q_list[i], cu_q_list[i + 1]
            ks, ke = cu_k_list[i], cu_k_list[i + 1]
            lq, lk = qe - qs, ke - ks
            if lq <= 0:
                continue
            qi = q_packed[qs:qe]
            ki = k_packed[ks:ke]
            vi = v_packed[ks:ke]
            if lk == lq:
                outs.append(_cudnn_causal_sdpa(qi, ki, vi, scale))
            else:
                # Left-halo CP boundary segment (K > Q): bottom-right causal via flash_attn_func
                outs.append(
                    flash_attn_func(
                        qi.unsqueeze(0),
                        ki.unsqueeze(0),
                        vi.unsqueeze(0),
                        dropout_p=0.0,
                        softmax_scale=scale,
                        causal=True,
                        deterministic=kernels._CP_FLASH_DETERMINISTIC,
                    ).squeeze(0)
                )
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

    kernels._flash_varlen_with_long_prefix_guard = cudnn_varlen
    _BLOCKDIAG_CUDNN_INSTALLED = True


@contextmanager
def cp1_vlm_pack_context(doc_lens: Sequence[int]):
    """Process-wide context carrying packed per-document lengths for CP=1 VLM full-attention layers.

    Uses a module global (not threading.local) because PyTorch's C++ autograd engine runs
    activation-checkpointing recompute hooks on a separate worker thread.
    """
    global _CP1_PACK_DOCS
    prev = _CP1_PACK_DOCS
    _CP1_PACK_DOCS = tuple(int(x) for x in doc_lens if int(x) > 0)
    try:
        yield
    finally:
        _CP1_PACK_DOCS = prev


def current_cp1_vlm_pack_docs() -> tuple[int, ...] | None:
    return _CP1_PACK_DOCS


def install_cp1_vlm_pack_attn(model: torch.nn.Module) -> int:
    """Wrap Qwen3.5 / Qwen3.5-MoE full-attention modules to split packed CP=1 docs into cuDNN SDPA.

    AutoModel's ``Qwen3NextAttention`` runs ``self.attn_func(q, k, v, **_attn_kwargs)`` with
    ``q/k/v`` shaped ``[B=1, H, S_aligned, D]`` under ``backend.attn='sdpa'``. When
    ``cp1_vlm_pack_context(doc_lens)`` is active, each document slice runs causal cuDNN SDPA
    independently (zero cross-doc attention leakage) and any trailing EP/align pad tokens are
    zeroed out.
    """
    from nemo_automodel.components.models.qwen3_next.layers import Qwen3NextAttention

    wrapped = 0
    for mod in model.modules():
        if not isinstance(mod, Qwen3NextAttention):
            continue
        if getattr(mod, "_molt_cp1_pack_wrapped", False):
            continue
        orig_attn_func = mod.attn_func

        def _make_dispatch(orig_fn):
            def _dispatch(query, key, value, **kwargs):
                doc_lens = current_cp1_vlm_pack_docs()
                if doc_lens is None:
                    return orig_fn(query, key, value, **kwargs)
                # query/key/value are [B=1, H, S_aligned, D]
                bsz, hq, total_len, hd = query.shape
                assert bsz == 1, f"CP=1 VLM packed attention expects B=1, got {bsz}"
                scale = kwargs.get("scale", None)
                enable_gqa = hq != key.shape[1]
                # Fast path: single doc filling the whole tensor (common for 100K+ solo)
                if len(doc_lens) == 1 and doc_lens[0] == total_len:
                    with sdpa_kernel(
                        [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
                        set_priority=True,
                    ):
                        return F.scaled_dot_product_attention(
                            query, key, value, is_causal=True, scale=scale, enable_gqa=enable_gqa
                        )
                chunks = []
                off = 0
                with sdpa_kernel(
                    [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION],
                    set_priority=True,
                ):
                    for dlen in doc_lens:
                        end = off + dlen
                        q_i = query[:, :, off:end, :]
                        k_i = key[:, :, off:end, :]
                        v_i = value[:, :, off:end, :]
                        o_i = F.scaled_dot_product_attention(
                            q_i, k_i, v_i, is_causal=True, scale=scale, enable_gqa=enable_gqa
                        )
                        chunks.append(o_i)
                        off = end
                if off < total_len:
                    # Keep pad positions zeroed (never read by loss; matches packed_seq_ids == 0)
                    chunks.append(query.new_zeros((bsz, hq, total_len - off, hd)))
                return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)

            return _dispatch

        mod.attn_func = _make_dispatch(orig_attn_func)
        mod._molt_cp1_pack_wrapped = True
        wrapped += 1
    return wrapped


def attention_save_ops() -> set:
    """Attention kernels whose outputs selective AC saves (MOLT_SAC_SAVE_ATTN=1)."""
    aten = torch.ops.aten
    ops = {
        aten._scaled_dot_product_flash_attention.default,
        aten._scaled_dot_product_cudnn_attention.default,
        aten._scaled_dot_product_efficient_attention.default,
    }
    for ns, name in (
        ("flash_attn_3", "_flash_attn_forward"),
        ("flash_attn", "_flash_attn_varlen_forward"),
        ("flash_attn", "_flash_attn_forward"),
    ):
        packet = getattr(getattr(torch.ops, ns), name, None) if hasattr(torch.ops, ns) else None
        if packet is not None:
            ops.add(packet.default)
    return ops
