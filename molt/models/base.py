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
#
# Adapted from OpenRLHF (https://github.com/OpenRLHF/OpenRLHF),
# Copyright (c) OpenRLHF contributors, licensed under the Apache License, Version 2.0.

import inspect
import os
from contextlib import contextmanager, nullcontext
from importlib.util import find_spec
from pathlib import Path
from typing import Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from molt.trainer.fsdp.packing import (
    is_automodel_custom_model,
    pack_padded_batch,
    unpack_to_padded,
)

from .utils import (
    attach_nemo_moe_aux_loss,
    configure_nemo_moe_aux_loss,
    move_model_to_cpu_for_offload,
    resolve_ac_mode,
)


def _detect_moe_arch(pretrain_or_model) -> bool:
    """Lightweight MoE detection from HF config (no model load)."""
    if not isinstance(pretrain_or_model, str):
        return False
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
        archs = getattr(cfg, "architectures", None) or []
        if any("Moe" in a or "MoE" in a for a in archs):
            return True
        for k in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
            n = getattr(cfg, k, None)
            if isinstance(n, int) and n > 1:
                return True
    except Exception:
        return False
    return False


def _has_hf_flash_attn_2() -> bool:
    try:
        from transformers.utils import is_flash_attn_2_available

        return bool(is_flash_attn_2_available())
    except Exception:
        return find_spec("flash_attn") is not None


_HF_ATTN_IMPLEMENTATIONS = {"eager", "sdpa", "flash_attention_2", "flash_attention_3", "te"}
# "tilelang" drives AutoModel's DSA (DeepSeek-style sparse attention) TileLang
# kernels — the indexer + sparse MLA path for glm_moe_dsa / deepseek_v3.2.
_CUSTOM_ATTN_IMPLEMENTATIONS = {"te", "sdpa", "flex", "tilelang"}
_ALL_ATTN_IMPLEMENTATIONS = _HF_ATTN_IMPLEMENTATIONS | _CUSTOM_ATTN_IMPLEMENTATIONS


def _validate_attn_implementation(attn_implementation: str) -> None:
    if attn_implementation not in _ALL_ATTN_IMPLEMENTATIONS:
        choices = ", ".join(sorted(_ALL_ATTN_IMPLEMENTATIONS))
        raise ValueError(f"Unsupported attention implementation {attn_implementation!r}; choose one of: {choices}")
    if attn_implementation == "te" and find_spec("transformer_engine") is None:
        raise ValueError("--fsdp.attn_implementation te requires transformer-engine to be installed.")


def _resolve_custom_backend_attn(
    attn_implementation: str, packing_samples: bool, *, is_vlm: bool = False, cp_size: int = 1
) -> str:
    if packing_samples:
        if is_vlm and (cp_size > 1 or os.environ.get("MOLT_VLM_CP1_PACK", "0") == "1"):
            # Qwen3.5 VLM block-diagonal CP (or CP=1 packed cuDNN) packing requires AutoModel's sdpa backend.
            return "sdpa"
        if attn_implementation == "te":
            return "te"
        if attn_implementation == "tilelang":
            # DSA (glm_moe_dsa / deepseek_v3.2) is THD-native: its sparse indexer
            # *requires* qkv_format='thd', which is exactly the packed layout.
            return "tilelang"
        if attn_implementation == "flash_attention_2":
            raise ValueError(
                "--fsdp.packing_samples with AutoModel custom models requires --fsdp.attn_implementation te. "
                "HF fallback packing is removed in this branch."
            )
        raise ValueError(
            "--fsdp.packing_samples supports only --fsdp.attn_implementation te, tilelang, or flash_attention_2."
        )

    if attn_implementation in _CUSTOM_ATTN_IMPLEMENTATIONS:
        return attn_implementation

    print(f"[Attn] AutoModel custom models do not use {attn_implementation}; using sdpa backend.")
    return "sdpa"


def _will_use_hf_model(pretrain_or_model, default: bool = True) -> bool:
    """True if this model would load through the plain HF transformers path.

    The AutoModel (NVIDIA-NeMo/Automodel) backend is the preferred path (native
    CP/EP/TP, custom MoE+EP parallelizer, TE fused attention). HF is a fallback for
    models with no registered native class and supports only text +
    flash_attention_2 + packing (no CP/EP/TP).
    """
    if not isinstance(pretrain_or_model, str):
        return False
    try:
        from nemo_automodel._transformers.model_init import get_is_hf_model
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
        return get_is_hf_model(cfg, force_hf=False)
    except Exception:
        return default


def _class_source_supports_thd_packing(model_cls) -> bool:
    try:
        source_path = inspect.getsourcefile(model_cls)
    except (TypeError, OSError):
        return False
    if not source_path:
        return False
    try:
        source = Path(source_path).read_text(errors="ignore")
    except OSError:
        return False
    # THD packing is signalled by qkv_format='thd' plus per-sequence cu_seqlens.
    return "qkv_format" in source and "cu_seqlens" in source


def _automodel_arch_supports_thd_packing(pretrain_or_model) -> bool:
    """Return whether AutoModel's custom class consumes THD packing kwargs."""
    # Only reached with a model-path string (the pre-instantiated branch returns earlier).
    try:
        from nemo_automodel._transformers.registry import ModelRegistry
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
        archs = getattr(cfg, "architectures", None) or []
        if not archs:
            return False
        # model_arch_name_to_cls is a _LazyArchMapping (no .get()) — use contains/getitem.
        _arch_map = ModelRegistry.model_arch_name_to_cls
        model_cls = _arch_map[archs[0]] if archs[0] in _arch_map else None
        return bool(model_cls) and _class_source_supports_thd_packing(model_cls)
    except Exception:
        return False


def _automodel_custom_supports_thd_packing(model: nn.Module) -> bool:
    if not is_automodel_custom_model(model):
        return False
    return any(_class_source_supports_thd_packing(cls) for cls in type(model).__mro__)


class _AttrDict(dict):
    """Dict output that also supports ``output.foo`` trainer access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def _normalize_output(output):
    if isinstance(output, torch.Tensor):
        return _AttrDict(logits=output)
    if isinstance(output, dict) and not isinstance(output, _AttrDict):
        return _AttrDict(output)
    return output


def _first_token_id(config, *attr_names):
    """First integer token id among ``attr_names`` on the VLM config, else None.

    VLM families name the media placeholder id differently (image_token_id /
    image_token_index / img_context_token_id). Uses ``isinstance(int)`` (not
    truthiness) so a valid id of 0 is not skipped.
    """
    for name in attr_names:
        tid = getattr(config, name, None)
        if isinstance(tid, int):
            return tid
    return None


def _mtp_off_kwargs(pretrain_or_model) -> dict:
    """Return the ``from_pretrained`` config-override kwarg that disables the MTP head.

    The training actor never uses the multi-token-prediction head (rollout spec-decode
    loads its own copy in vLLM). AutoModel deep-merges nested config dicts, so
    ``text_config={...}`` patches just that field (same mechanism as the recipe yaml's
    ``text_config.mtp_num_hidden_layers: 0``). Returns ``{}`` when MTP is absent or the
    path can't be introspected."""
    if not isinstance(pretrain_or_model, str):
        return {}
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
    except Exception:
        return {}
    text_config = getattr(cfg, "text_config", None)
    target = text_config if text_config is not None else cfg
    # MoE families name the MTP-depth config key differently (all keys tried below);
    # disable whichever the config enables. Needed even when a checkpoint declares MTP
    # modules but ships no MTP weights (building them would fail the weight load).
    disabled = {
        k: 0 for k in ("mtp_num_hidden_layers", "num_nextn_predict_layers", "num_mtp_modules") if getattr(target, k, 0)
    }
    if not disabled:
        return {}
    return {"text_config": disabled} if text_config is not None else disabled


class BaseModel(nn.Module):
    """Shared base for the RL model wrappers (``Actor`` and ``Critic``).

    Owns what they share: building the model via AutoModel's ``from_pretrained``
    (HF weights + per-arch TP plan + FSDP2 wrap + optional CP hooks / activation
    checkpointing), the input prep + model call (``_forward_backbone``), and the
    full-sequence restore. Subclasses add only their head's ``forward``: ``Actor``
    returns log-probs/entropy, ``Critic`` per-token values.
    """

    def __init__(
        self,
        pretrain_or_model,
        attn_implementation: str = "flash_attention_2",
        param_dtype: str = "bf16",
        device_mesh=None,
        moe_mesh=None,
        distributed_config=None,
        moe_config=None,
        activation_checkpointing: Union[bool, str] = False,
        packing_samples: bool = False,
        temperature: float = 1.0,
        freeze_visual_encoder: bool = False,
        freeze_moe_router: bool = False,
        use_fp32_master_weights: bool = True,
        moe_aux_loss_coef: float = 0.0,
        routing_replay: bool = False,
        lora_dim: int = 0,
        lora_alpha: int = 32,
        lora_target_modules: list[str] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected {type(self).__name__} keyword argument(s): {unexpected}")
        self.temperature = temperature
        self.packing_samples = packing_samples
        self.device_mesh = device_mesh
        # HybridEP all-gathers a [tokens, experts] routing map, so every rank in an EP
        # group must pack the same token count. Other dispatchers don't shape-collect.
        ep_dims = getattr(moe_mesh, "mesh_dim_names", ()) or ()
        self._ep_pad_group = (
            moe_mesh.get_group("ep")
            if "ep" in ep_dims
            and moe_mesh["ep"].size() > 1
            and os.environ.get("MOLT_MOE_DISPATCHER", "hybridep").lower() == "hybridep"
            else None
        )
        mesh_dims = getattr(device_mesh, "mesh_dim_names", ()) or ()
        cp_mesh = device_mesh["cp"] if device_mesh is not None and "cp" in mesh_dims else None
        self.cp_size = cp_mesh.size() if cp_mesh is not None else 1
        # LoRA rides AutoModel's native PEFT path: from_pretrained patches the adapters in and
        # freezes the base weights (the optimizer already selects requires_grad params). The
        # config is kept for the HF export, which writes an is_peft adapter directory.
        self.peft_config = None
        if lora_dim > 0:
            from nemo_automodel.components._peft.lora import PeftConfig

            self.peft_config = PeftConfig(
                dim=lora_dim,
                alpha=lora_alpha,
                target_modules=list(lora_target_modules or []),
                match_all_linear=not lora_target_modules,
            )

        if not isinstance(pretrain_or_model, str):
            if self.peft_config is not None:
                raise ValueError("LoRA needs a checkpoint path: from_pretrained injects the adapters.")
            self.model = pretrain_or_model
            self.is_vlm = False
            self._packing_style = "automodel" if is_automodel_custom_model(self.model) else "hf"
            configure_nemo_moe_aux_loss(self.model, moe_aux_loss_coef)
            if self.packing_samples and self._packing_style == "automodel":
                if not _automodel_custom_supports_thd_packing(self.model):
                    raise ValueError(
                        "This pre-instantiated AutoModel custom model does not consume THD packing kwargs. "
                        "Use an AutoModel custom TE model or disable --fsdp.packing_samples."
                    )
            if self.packing_samples and self._packing_style == "hf":
                cfg = getattr(self.model, "config", None)
                if getattr(cfg, "_attn_implementation", None) != "flash_attention_2" or not _has_hf_flash_attn_2():
                    raise ValueError(
                        "HF packed sequence requires flash_attention_2 and flash-attn. "
                        "Use an AutoModel custom TE model or load the HF model with flash_attention_2."
                    )
            return

        from molt.utils.utils import convert_to_torch_dtype, is_vlm_model

        # Trainable actors keep fp32 master weights unless the architecture
        # requires compute-dtype parameters. FSDP2 handles bf16 fwd/bwd via
        # MixedPrecisionPolicy.
        compute_dtype = convert_to_torch_dtype(param_dtype)
        is_moe = _detect_moe_arch(pretrain_or_model)
        ep_active = moe_mesh is not None
        if is_moe and not ep_active:
            raise ValueError("MoE models require --fsdp.ep_size > 1 in the AutoModel custom-only branch.")
        use_hf_model = _will_use_hf_model(pretrain_or_model)
        # EP dispatch is a nemo_automodel custom-path feature; HF has no equivalent. An
        # HF-fallback model under active EP would silently mis-shard experts / train on
        # wrong grads, so forbid it loudly. (TP/CP run on HF, so they aren't gated here.)
        if use_hf_model and ep_active:
            raise RuntimeError(
                f"{pretrain_or_model!r}: architecture not in nemo_automodel's ModelRegistry, so molt "
                "would fall back to HF transformers — which has no expert-parallel (EP) dispatch, but "
                "EP is active here (ep_size>1). The HF fallback is forbidden under EP. Use a checkpoint "
                "whose `architectures` is natively registered (e.g. omni3: NemotronH_Nano_Omni_Reasoning_V3, "
                "the official GA model — not a renamed alias), or run with ep_size=1."
            )
        if packing_samples:
            if not use_hf_model and not _automodel_arch_supports_thd_packing(pretrain_or_model):
                raise ValueError(
                    "AutoModel custom implementation for this architecture does not consume THD packing kwargs; "
                    "use --fsdp.attn_implementation te with a THD-capable custom model or disable packing."
                )
            # HF packing works only with FA2's varlen kernel: sdpa ignores the
            # cu_seq_lens kwargs and would silently fuse packed-row boundaries.
            if use_hf_model and (attn_implementation != "flash_attention_2" or not _has_hf_flash_attn_2()):
                raise ValueError(
                    "HF model packing requires --fsdp.attn_implementation flash_attention_2 with flash-attn installed. "
                    "Disable --fsdp.packing_samples or use FA2 (sdpa would silently fuse packed-batch boundaries)."
                )

        _validate_attn_implementation(attn_implementation)
        # fp32 master weights (including MoE): matches AutoModel's master-weight
        # contract (NVIDIA-NeMo/Automodel PR #2379) — load in fp32, let FSDP2's
        # MixedPrecisionPolicy(param_dtype=bf16) do bf16 fwd/bwd. A bf16 master
        # rounds away AdamW updates (~LR < bf16 ULP) at small LR, so the MoE never learns.
        # LoRA is the exception: AutoModel's PEFT path loads compute-dtype weights, and fp32
        # masters gave sdpa fp32 q/k against bf16 v; LoRA's high LR does not need fp32 masters.
        if self.peft_config is not None:
            use_fp32_master_weights = False
        torch_dtype = compute_dtype if not use_fp32_master_weights else torch.float32
        self.is_vlm = is_vlm_model(pretrain_or_model)

        if self.is_vlm:
            from nemo_automodel import NeMoAutoModelForImageTextToText as ModelCls
        else:
            from nemo_automodel import NeMoAutoModelForCausalLM as ModelCls

        # AutoModel owns attention selection (forces sdpa under CP, falls back
        # FA2->sdpa when a model lacks FA2). When no custom path matches (e.g. dense
        # Qwen3-8B) it uses HF transformers directly — fine for dense models, which
        # lack the MoE/EP/CP features anyway. Log once so MoE users notice a silent degrade.
        if use_hf_model and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
            print(
                f"[AutoModel] WARNING: no native AutoModel implementation matched {pretrain_or_model!r} "
                "(architecture not in nemo_automodel ModelRegistry) — falling back to HuggingFace "
                "transformers. The native path (custom MoE/EP parallelizer, selective activation "
                "checkpointing, TE attention) is OFF. For MoE / hybrid-SSM (Mamba) checkpoints this can "
                "silently degrade throughput AND break activation-checkpoint recompute determinism. "
                "Verify this checkpoint's `architectures` is registered if you expected the native path."
            )
        # AutoModel custom drives attention/MoE through a BackendConfig and hands
        # from_pretrained "sdpa": passing "te" would also fire AutoModel's own post-init
        # TE injection (auto_model.py) on top of the backend's. HF rejects the `backend`
        # kwarg, so we omit it there and pass attn_implementation through unchanged.
        attn_for_from_pretrained = attn_implementation
        backend_kwarg: dict = {}
        if not use_hf_model:
            from nemo_automodel.components.models.common.utils import BackendConfig

            backend_attn = _resolve_custom_backend_attn(
                attn_implementation, packing_samples, is_vlm=self.is_vlm, cp_size=self.cp_size
            )
            using_te = backend_attn == "te"
            # Disable TE fused RoPE everywhere: VLM mRoPE position tensors don't match
            # the simpler 4D rotary layout the fused kernel expects (first surfaced under
            # Qwen3.5-MoE CP; disabled unconditionally to keep RoPE correct on all paths).
            if os.environ.get("MOLT_ATTN_OVERRIDE"):
                backend_attn = os.environ["MOLT_ATTN_OVERRIDE"]
                using_te = backend_attn == "te"
            backend_cfg = {"attn": backend_attn, "rope_fusion": False}
            # Pin the MoE dispatcher (BackendConfig otherwise auto-selects on deep_ep
            # importability, silently changing the training path). Default hybridep to
            # match AutoModel; == deepep on intra-node NVLink. Override MOLT_MOE_DISPATCHER
            # (d580 recipes pin deepep — cross-node hybridep/DOCA-GPUNetIO fails there).
            backend_cfg["dispatcher"] = os.environ.get("MOLT_MOE_DISPATCHER", "hybridep")
            # Linear (GEMM) + experts backend follow the attention choice by default
            # (TE attn -> TE linear/experts, else torch). Some models decouple them
            # (e.g. sparse-attn arch needs sdpa but wants TE linear + gmm experts), so
            # MOLT_LINEAR_BACKEND / MOLT_MOE_EXPERTS override the attn-coupled default.
            linear_backend = os.environ.get("MOLT_LINEAR_BACKEND")
            experts_backend = os.environ.get("MOLT_MOE_EXPERTS")
            if linear_backend:
                backend_cfg["linear"] = linear_backend
            elif not using_te:
                backend_cfg["linear"] = "torch"
            if experts_backend:
                backend_cfg["experts"] = experts_backend
            elif not using_te:
                backend_cfg["experts"] = "torch_mm"
            # RMS-norm precision. bf16 RMSNorm recomputes non-deterministically under
            # activation checkpointing (-> CheckpointError) and destabilizes the MoE grad
            # norm. Default fp32 (matches AutoModel reference recipes). Override: MOLT_RMS_NORM.
            backend_cfg["rms_norm"] = os.environ.get("MOLT_RMS_NORM", "torch_fp32")
            # Force the MoE router to fp32 (BackendConfig defaults the gate linear to
            # the bf16 bulk dtype). A bf16 router drifts from vLLM's fp32 router ->
            # rollout-vs-train logprobs diverge and vllm_kl climbs. Matches slime/verl.
            # Override: MOLT_GATE_PRECISION.
            backend_cfg["gate_precision"] = os.environ.get("MOLT_GATE_PRECISION", "float32")
            # Opt-in MoE MFU backend knobs (all default-OFF for A/B benchmarking)
            if os.environ.get("MOLT_MOE_SHARED_EXPERT_OVERLAP", "0") == "1":
                backend_cfg["shared_expert_overlap"] = True
            if os.environ.get("MOLT_MOE_HYBRIDEP_PERMUTE_FUSION", "0") == "1":
                backend_cfg["dispatcher_hybridep_permute_fusion"] = True
            if os.environ.get("MOLT_MOE_HYBRIDEP_COMPACT_ROUTING", "0") == "1":
                backend_cfg["dispatcher_hybridep_compact_routing"] = True
            if os.environ.get("MOLT_MOE_ASYNC_DISPATCH", "0") == "1":
                backend_cfg["dispatcher_async_dispatch"] = True
            if os.environ.get("MOLT_MOE_ENABLE_FSDP_OPTS", "0") == "1":
                backend_cfg["enable_fsdp_optimizations"] = True
            if os.environ.get("MOLT_MOE_COMPILE_ROUTER", "0") == "1":
                backend_cfg["compile_router_weight"] = True
            if os.environ.get("MOLT_MOE_DISPATCHER_NUM_SMS"):
                backend_cfg["dispatcher_num_sms"] = int(os.environ["MOLT_MOE_DISPATCHER_NUM_SMS"])
            if os.environ.get("MOLT_MOE_RECOMPUTE_CACHE"):
                backend_cfg["dispatcher_recompute_cache"] = os.environ["MOLT_MOE_RECOMPUTE_CACHE"]
            # Non-blocking HybridEP dispatch (no per-layer host sync); overflow trips a device assert.
            if os.environ.get("MOLT_MOE_CAPACITY_FACTOR"):
                backend_cfg["dispatcher_capacity_factor"] = float(os.environ["MOLT_MOE_CAPACITY_FACTOR"])
            # Only valid when every EP rank dispatches the same token count (MOLT_EP_CP_PAD_SYNC=1).
            if os.environ.get("MOLT_MOE_EQUAL_TOKEN_COUNTS", "0") == "1":
                if os.environ.get("MOLT_EP_CP_PAD_SYNC", "1") != "1":
                    raise ValueError("MOLT_MOE_EQUAL_TOKEN_COUNTS=1 requires MOLT_EP_CP_PAD_SYNC=1")
                backend_cfg["dispatcher_equal_token_counts"] = True
            if os.environ.get("MOLT_MOE_HYBRIDEP_MAX_TOKENS_PER_RANK"):
                backend_cfg["dispatcher_hybridep_max_tokens_per_rank"] = int(
                    os.environ["MOLT_MOE_HYBRIDEP_MAX_TOKENS_PER_RANK"]
                )
            attn_for_from_pretrained = "sdpa"
            backend_kwarg = {"backend": BackendConfig(**backend_cfg)}
            cp_sdpa = os.environ.get("MOLT_CP_SDPA_BACKEND", "")
            if cp_sdpa:
                # AutoModel wraps every forward in sdpa_kernel(sdpa_method) and sets the same
                # backends globally; under CP it defaults to [FLASH, EFFICIENT], so the backend
                # set must be widened here as well as prioritised in forward().
                backend_kwarg["sdpa_method"] = [b.lower() for b in _CP_SDPA_BACKENDS[cp_sdpa]]
                if cp_sdpa == "fa3":
                    from molt.models.fa3 import install_cp_ring_fa3

                    install_cp_ring_fa3()
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(
                    f"[Attn] AutoModel custom backend={backend_attn}; config attn_implementation=sdpa; "
                    f"cp_sdpa={cp_sdpa or 'default'}."
                )

        # AutoModel bundles device_mesh/moe_mesh/distributed_config/moe_config/AC into
        # a single DistributedSetup; wrap our pre-built meshes via MeshContext.from_meshes.
        from nemo_automodel.components.distributed.config import DistributedSetup
        from nemo_automodel.components.distributed.mesh import MeshContext

        # `activation_checkpointing` is the gradient_checkpoint CLI value (str | bool).
        # Default "full" matches AutoModel's MoE/deepep recipes; pass "selective" for
        # TorchTitan per-op AC.
        ac_setting = resolve_ac_mode(activation_checkpointing)
        dist_setup = DistributedSetup(
            mesh_context=MeshContext.from_meshes(device_mesh, moe_mesh),
            strategy_config=distributed_config,
            moe_parallel_config=moe_config,
            activation_checkpointing=ac_setting,
        )
        # Optional whole-layer activation checkpointing (MOLT_FULL_LAYER_AC=1):
        # uses AutoModel's apply_full_layer_checkpointing_to_layers (1 boundary tensor/layer
        # instead of 4 submodule checkpoints/layer), cutting AC boundary VRAM by 4x on
        # deep models such as Qwen3.8-27B (64L, H=5120: 100 GiB -> 25 GiB at CP=4).
        _orig_full_layer_ac = None
        _fsdp_parallelizer_cls = None
        if os.environ.get("MOLT_FULL_LAYER_AC", "0") == "1" and ac_setting is True:
            try:
                from nemo_automodel.components.distributed.parallelizer import ModelParallelizer

                _fsdp_parallelizer_cls = ModelParallelizer
                _orig_full_layer_ac = ModelParallelizer._use_full_layer_activation_checkpointing
                ModelParallelizer._use_full_layer_activation_checkpointing = lambda self, model: True
            except Exception:
                _fsdp_parallelizer_cls = None
        # Partial activation checkpointing: MOLT_PARTIAL_AC_STRIDE=N checkpoints every N-th
        # decoder layer; MOLT_AC_NUM_LAYERS=K checkpoints K evenly spaced layers (K=0 -> none).
        # Covers both the dense full-layer path and the MoE parallelizer's apply_ac.
        _partial_ac_stride = int(os.environ.get("MOLT_PARTIAL_AC_STRIDE", "0") or "0")
        _ac_num_layers = os.environ.get("MOLT_AC_NUM_LAYERS", "")
        _ac_mlp_only = os.environ.get("MOLT_AC_MLP_ONLY", "0") == "1"
        _partial_ac = _partial_ac_stride > 1 or _ac_num_layers != "" or _ac_mlp_only

        def _ac_kept(n_layers: int) -> set:
            if _ac_num_layers != "":
                k = min(int(_ac_num_layers), n_layers)
                return {int(i * n_layers / k) for i in range(k)} if k > 0 else set()
            return {i for i in range(n_layers) if i % _partial_ac_stride == 0}

        def _log_partial_ac(kind: str, kept: int, total: int) -> None:
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"[PartialAC] {kind}: checkpointing {kept}/{total} decoder layers", flush=True)

        _orig_apply_full_ac = None
        _true_apply_full_ac = None
        _true_moe_apply_ac = None
        _ac_mod = None
        _moe_par_mod = None
        _orig_moe_apply_ac = None
        # MOLT_SAC_SAVE_ATTN=1: full-attention SDPA/FA3-only Selective AC saves attention kernel
        # outputs (~0.8-1.0 GiB/layer) on full-attention layers (skipping O(S^2) recompute) while
        # keeping GDN and ViT blocks on standard full-layer AC (FSDP2-safe for dense + MoE).
        if os.environ.get("MOLT_SAC_SAVE_ATTN", "0") == "1":
            import nemo_automodel.components.distributed.activation_checkpointing as _ac_mod
            import nemo_automodel.components.distributed.parallelizer as _par_mod
            import nemo_automodel.components.moe.parallelizer as _moe_par_mod

            _true_apply_full_ac = _ac_mod.apply_full_layer_checkpointing_to_layers
            _sac_apply = _make_sac_attn_full_ac(_ac_mod)
            _ac_mod.apply_full_layer_checkpointing_to_layers = _sac_apply
            _par_mod.apply_full_layer_checkpointing_to_layers = _sac_apply

            _true_moe_apply_ac = _moe_par_mod.apply_ac
            _moe_par_mod.apply_ac = _make_sac_attn_moe_ac(_ac_mod, _true_moe_apply_ac)
        if _partial_ac:
            import nemo_automodel.components.distributed.activation_checkpointing as _ac_mod
            import nemo_automodel.components.distributed.parallelizer as _par_mod
            import nemo_automodel.components.moe.parallelizer as _moe_par_mod
            from nemo_automodel.shared.model_utils import iter_transformer_and_mtp_blocks

            _orig_apply_full_ac = _ac_mod.apply_full_layer_checkpointing_to_layers

            def _wrap_mlp_ac(layer) -> bool:
                from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
                    CheckpointImpl,
                    checkpoint_wrapper,
                )
                mlp = getattr(layer, "mlp", None)
                if mlp is None:
                    return False
                layer.mlp = checkpoint_wrapper(
                    mlp, checkpoint_impl=CheckpointImpl.NO_REENTRANT, preserve_rng_state=False
                )
                return True

            def _partial_full_ac(model, layers, *a, **kw):
                # Partition ViT vision encoder blocks from LLM decoder blocks (freeze_vision_tower
                # runs AFTER apply_ac!). ViT blocks ALWAYS stay full-AC'd (skipping them leaks
                # 28-48 GiB of visual activations on 100K+ multi-turn rollouts), while
                # MOLT_AC_NUM_LAYERS=K and MOLT_AC_MLP_ONLY count ONLY LLM decoder layers.
                vision_layers = [ly for ly in layers if "Vision" in type(ly).__name__]
                llm_layers = [ly for ly in layers if "Vision" not in type(ly).__name__]
                target = llm_layers if llm_layers else list(layers)
                if _ac_mlp_only and _ac_num_layers == "" and _partial_ac_stride <= 1:
                    n_mlp = sum(1 for ly in target if _wrap_mlp_ac(ly))
                    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                        print(
                            f"[PartialAC] dense: MLP-only AC on {n_mlp}/{len(target)} decoder layers "
                            f"(+ {len(vision_layers)} ViT full AC)",
                            flush=True,
                        )
                    return _orig_apply_full_ac(model, vision_layers, *a, **kw) if vision_layers else None
                keep = _ac_kept(len(target))
                kept = [ly for i, ly in enumerate(target) if i in keep]
                if _ac_mlp_only:
                    n_mlp = sum(1 for i, ly in enumerate(target) if i not in keep and _wrap_mlp_ac(ly))
                    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                        print(
                            f"[PartialAC] dense: hybrid {len(kept)} full/SAC + {n_mlp} MLP-only / "
                            f"{len(target)} decoder layers (+ {len(vision_layers)} ViT full AC)",
                            flush=True,
                        )
                else:
                    _log_partial_ac("dense", len(kept), len(target))
                all_ac = vision_layers + kept
                return _orig_apply_full_ac(model, all_ac, *a, **kw) if all_ac else None

            _ac_mod.apply_full_layer_checkpointing_to_layers = _partial_full_ac
            _par_mod.apply_full_layer_checkpointing_to_layers = _partial_full_ac

            _orig_moe_apply_ac = _moe_par_mod.apply_ac

            def _partial_moe_apply_ac(model, *a, **kw):
                if _ac_num_layers == "" and _partial_ac_stride <= 1:
                    return _orig_moe_apply_ac(model, *a, **kw)
                blocks = [blk for _, _, blk in iter_transformer_and_mtp_blocks(model)]
                keep = _ac_kept(len(blocks))
                for i, blk in enumerate(blocks):
                    if i not in keep:
                        blk._nemo_disable_activation_checkpointing = True
                _log_partial_ac("moe", len(keep), len(blocks))
                return _orig_moe_apply_ac(model, *a, **kw)

            _moe_par_mod.apply_ac = _partial_moe_apply_ac
        try:
            self.model = ModelCls.from_pretrained(
                pretrain_or_model,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
                attn_implementation=attn_for_from_pretrained,
                distributed_setup=dist_setup,
                use_liger_kernel=False,
                has_packed_sequence=packing_samples and not (self.is_vlm and (self.cp_size > 1 or os.environ.get("MOLT_VLM_CP1_PACK", "0") == "1")),
                force_hf=False,
                freeze_config={"freeze_vision_tower": True} if freeze_visual_encoder else None,
                peft_config=self.peft_config,
                # Disable the MTP head via AutoModel's config-override deep-merge (see
                # _mtp_off_kwargs); no-op without MTP.
                **_mtp_off_kwargs(pretrain_or_model),
                **backend_kwarg,
            )
        finally:
            if _fsdp_parallelizer_cls is not None and _orig_full_layer_ac is not None:
                _fsdp_parallelizer_cls._use_full_layer_activation_checkpointing = _orig_full_layer_ac
            _restore_full_ac = _true_apply_full_ac or _orig_apply_full_ac
            if _ac_mod is not None and _restore_full_ac is not None:
                _ac_mod.apply_full_layer_checkpointing_to_layers = _restore_full_ac
                import nemo_automodel.components.distributed.parallelizer as _par_mod
                _par_mod.apply_full_layer_checkpointing_to_layers = _restore_full_ac
            _restore_moe_ac = _true_moe_apply_ac or _orig_moe_apply_ac
            if _moe_par_mod is not None and _restore_moe_ac is not None:
                _moe_par_mod.apply_ac = _restore_moe_ac
        # An unmatched --*.lora_target_modules leaves every parameter frozen (AutoModel freezes
        # the base before patching); fail instead of training nothing.
        if self.peft_config is not None and not any(p.requires_grad for p in self.model.parameters()):
            raise ValueError(
                "LoRA matched no modules: every parameter is frozen. Patterns match full module "
                "names (e.g. '*.q_proj'); a bare leaf name like 'q_proj' matches nothing."
            )
        self.model = move_model_to_cpu_for_offload(self.model, distributed_config)
        # from_pretrained may downgrade to HF even when custom was requested;
        # re-derive from the loaded class so the forward picks the right pack style.
        self._packing_style = "automodel" if is_automodel_custom_model(self.model) else "hf"
        configure_nemo_moe_aux_loss(self.model, moe_aux_loss_coef)
        if os.environ.get("MOLT_MOE_FUSED_NORMS"):
            _install_fused_moe_norms(self.model, os.environ["MOLT_MOE_FUSED_NORMS"])
        if (
            os.environ.get("MOLT_VLM_CP1_PACK", "0") == "1"
            and self.cp_size == 1
            and self.packing_samples
            and self.is_vlm
        ):
            from molt.models.b200_attn import install_cp1_vlm_pack_attn

            n_wrapped = install_cp1_vlm_pack_attn(self.model)
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"[VLM-CP1-Pack] wrapped {n_wrapped} full-attention modules with per-doc cuDNN SDPA", flush=True)
        if os.environ.get("MOLT_TORCH_COMPILE_LAYERS", "0") == "1":
            _compile_decoder_layers(self.model)
        if os.environ.get("MOLT_FP32_RESIDUAL", "0") == "1":
            _install_fp32_residual(self.model)
        if routing_replay:
            # R3: give every MoE gate a RouterReplay handle so the training forward
            # replays the rollout's expert selection. Done post from_pretrained (not via
            # MoEConfig) to stay model-agnostic. vLLM indexes its routing buffer by GLOBAL
            # decoder-layer id, so each gate replays against its own global-id row (read
            # from the module path); uniform-MoE models parse to 0..N-1 (no-op reorder).
            import re

            from nemo_automodel.components.moe.router_replay import RouterReplay

            # _build_routing_targets marks positions with no captured routing with a -1
            # sentinel ("keep the live selection"). Stock RouterReplay returns the target
            # verbatim, so -1 reaches the expert gather (torch.gather forbids negative
            # indices) -> device-side assert. Keep the live selection at the sentinels;
            # outside REPLAY super() returns live indices (>=0), so the where is a no-op.
            # No-ops once AutoModel upstreams the same where-guard.
            class _SentinelRouterReplay(RouterReplay):
                def apply(self, indices: torch.Tensor) -> torch.Tensor:
                    result = super().apply(indices)
                    return torch.where(result >= 0, result, indices)

            RouterReplay.clear_registry()
            gate_layer_ids: list[int] = []
            for name, module in self.model.named_modules():
                if hasattr(module, "router_replay"):  # an AutoModel MoE gate
                    module.router_replay = _SentinelRouterReplay()
                    m = re.search(r"layers\.(\d+)\b", name)
                    gate_layer_ids.append(int(m.group(1)) if m else len(gate_layer_ids))
            if not gate_layer_ids:
                raise RuntimeError("routing_replay is on but the model has no MoE router gates.")
            self._num_routing_gates = len(gate_layer_ids)
            self._moe_layer_global_ids = gate_layer_ids
            print(
                f"[R3] Routing replay enabled on {len(gate_layer_ids)} MoE gates at global layer ids {gate_layer_ids}."
            )
        if self.packing_samples:
            print("[Packing] Using AutoModel THD/TE packed path.")

        # Optionally freeze the MoE router/gate (keeps vLLM-vs-actor routing identical,
        # stabilizes training). Match by isinstance(Gate), NOT by name: the path varies by
        # arch and a `gate` name match would also catch the gated-MLP `gate_proj.weight`,
        # which is not a router. requires_grad=False drops it from the optimizer and refit.
        if freeze_moe_router:
            try:
                from nemo_automodel.components.moe.layers import Gate
            except ImportError:
                Gate = None
            n_frozen = 0
            if Gate is not None:
                for module in self.model.modules():
                    if isinstance(module, Gate):
                        for param in module.parameters(recurse=False):
                            param.requires_grad = False
                            n_frozen += 1
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"[MoE] freeze_moe_router=True: froze {n_frozen} router param tensors")

        # https://github.com/huggingface/transformers/issues/26877
        # Use `model.generate(use_cache=True)` instead.
        self.model.config.use_cache = False

        if self.is_vlm:
            self._vlm_config = self.model.config
            # Resolve once at construction so forward() doesn't redo the attribute
            # fallback per microbatch (field names vary across VLM families).
            self._image_token_id = _first_token_id(
                self._vlm_config, "image_token_id", "image_token_index", "img_context_token_id"
            )
            self._video_token_id = _first_token_id(
                self._vlm_config, "video_token_id", "video_token_index", "video_context_token_id"
            )

    def _restore_full_sequence(self, t, *, cp_forward, batch, seqlen, indices):
        """Map a per-token tensor back onto the full ``[B, seqlen]`` axis.

        Inverts whichever seq-axis transform the forward applied (they are mutually
        exclusive): CP sharding under cp>1, or real-token packing under cp1. No-op
        when neither is active.
        """
        if cp_forward:
            # Differentiable all-gather of this rank's CP shard back to the caller's
            # [B, seqlen] coordinates via the sharder layout (narrow for round_robin,
            # reshape for THD input_row_shape). The trailing slice drops the
            # cp-multiple pad the forward added.
            full = self._cp_sharder.gather_token_tensor(t, seq_dim=1, trim=True, fill=0.0)
            if indices is not None:
                packed_len = getattr(self, "_vlm_packed_len", int(indices.numel()))
                return unpack_to_padded(full[:, :packed_len], indices, batch, seqlen)
            return full[:, :seqlen]
        if self.packing_samples:
            # cp1 packing: scatter the packed [1, total] rows back to padded [B, seqlen].
            packed_len = getattr(self, "_vlm_packed_len", None)
            if packed_len is not None and t.size(1) > packed_len:
                t = t[:, :packed_len]
            return unpack_to_padded(t, indices, batch, seqlen)
        return t

    def _build_routing_targets(self, routed_experts, indices, cp_forward, pad_to_tokens=None):
        """Shard the R3 routing ids to this rank's forward token order (RouterReplay).

        ``routed_experts`` is ``(B, vllm_layers, topk, S)`` (rollout top-k expert ids per
        token, seq last). Returns one ``(num_tokens, topk)`` tensor per MoE gate, reordered
        to what the gate sees on this rank (CP-local under cp>1, pad-removed under packing,
        else plain ``B*S``). Positions with no captured routing carry a -1 sentinel that
        ``RouterReplay`` keeps at the live selection.

        vLLM indexes its layer dim by GLOBAL decoder-layer id, so we pick each gate's own
        global-id row (``_moe_layer_global_ids``); uniform-MoE ids are 0..N-1 (plain order).
        """
        n_gates = self._num_routing_gates
        global_ids = self._moe_layer_global_ids
        routing = routed_experts  # (B, vllm_layers, topk, S), seq last
        # The -1 fill keeps CP pad tokens out of expert 0, so RouterReplay leaves them at
        # the live selection.
        if cp_forward and self.packing_samples and indices is not None:
            # VLM block-diagonal packed CP: pack [B, L, K, S] -> [1, S_packed_aligned, L, K]
            # matching packed_ids before handing to ContextParallelSharder.
            b, n_layers, topk, s = routing.shape
            flat = routing.permute(0, 3, 1, 2).reshape(b * s, n_layers, topk).index_select(0, indices)
            target_len = getattr(self, "_vlm_packed_aligned_len", flat.shape[0])
            if flat.shape[0] < target_len:
                flat = F.pad(flat, (0, 0, 0, 0, 0, target_len - flat.shape[0]), value=-1)
            sharded = self._cp_sharder.shard_token_tensor(flat.unsqueeze(0), seq_dim=1, fill=-1)
            per_token = sharded.reshape(-1, n_layers, topk).long()
        elif cp_forward and self.packing_samples and not getattr(self, "is_vlm", False):
            # THD layouts shard the flattened [B*S] stream and take the token axes leading,
            # so hand the verb a token-major view; the shard returns one row per local token.
            per_token = self._cp_sharder.shard_token_tensor(routing.permute(0, 3, 1, 2), fill=-1).long()
        else:
            if cp_forward:
                routing = self._cp_sharder.shard_token_tensor(routing, seq_dim=3, fill=-1)
            b, n_layers, topk, s = routing.shape
            # (B, layers, topk, S) seq-last -> (B*S, layers, topk) token-major, one row per token
            per_token = routing.permute(0, 3, 1, 2).reshape(b * s, n_layers, topk).long()
            if self.packing_samples and indices is not None:
                per_token = per_token.index_select(0, indices)  # drop pad tokens for the packed order
                if pad_to_tokens is not None:
                    # VLM CP=1 pack uses -1 sentinel (matching CP>1) so RouterReplay keeps live balanced
                    # routing on pad tokens instead of flooding Expert 0 with 8x copies (which causes NaN).
                    pad_val = -1 if getattr(self, "_vlm_packed_len", None) is not None else 0
                    per_token = F.pad(per_token, (0, 0, 0, 0, 0, pad_to_tokens - per_token.shape[0]), value=pad_val)
        if per_token.shape[1] <= max(global_ids):
            raise ValueError(
                f"rollout routing has {per_token.shape[1]} layers but a MoE gate maps to global "
                f"layer {max(global_ids)} (have {n_gates} gates at ids {global_ids})."
            )
        return [per_token[:, gid, :].contiguous() for gid in global_ids]

    def _forward_backbone(
        self,
        sequences: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        cp_context_stack,
        mm_inputs: dict,
        output_hidden_states: bool = False,
        routed_experts: Optional[torch.Tensor] = None,
    ):
        """Input prep (packing / VLM token-type ids / CP sharding) + model call.

        Returns ``(output, rolled_sequences, cp_forward, indices, batch, seqlen)``:
        ``output`` is the normalized model output (``_AttrDict`` with ``logits`` and,
        for custom MoE, ``aux_loss``); the rest is the state ``_restore_full_sequence``
        needs to map a per-token tensor back onto the dense ``[B, seqlen]`` axis.
        ``Actor`` turns this into log-probs; ``Critic`` into per-token values.

        ``position_ids`` is normally recomputed internally; it stays an input for
        callers that precompute it (packed sequences / VLM mRoPE).
        """
        batch, seqlen = sequences.size()
        attn_kwargs: dict = {}
        indices = None
        pad_to_tokens = None  # set under EP-equalized packing; also pads the routing rows
        cp_forward = False
        cp_ctx_factory = nullcontext
        cp_batch = None  # built in the packed or padded branch below; None => no CP sharding
        self._cp_sharder = None  # set below under CP; read by _restore_full_sequence / _build_routing_targets
        self._vlm_packed_len = None
        cp1_vlm_pack_docs = None
        if (
            self.packing_samples
            and self.cp_size == 1
            and getattr(self, "is_vlm", False)
            and os.environ.get("MOLT_VLM_CP1_PACK", "0") == "1"
            and attention_mask is not None
        ):
            from molt.models.vlm_packing import _pad_mrope_positions, pack_vlm_batch_for_cp

            align_env = os.environ.get("MOLT_SEQ_ALIGN", "1")
            align_mult = 1 if align_env == "0" else (16 if align_env == "1" else int(align_env))
            pad_id = getattr(getattr(self.model, "config", None), "pad_token_id", None) or 0
            doc_lens = [int(x) for x in attention_mask.bool().sum(dim=-1).tolist() if int(x) > 0]
            (
                packed_ids,
                rolled_sequences,
                packed_pos_ids,
                packed_seq_ids,
                indices,
                packed_len,
            ) = pack_vlm_batch_for_cp(
                self.model,
                sequences,
                attention_mask,
                mm_inputs,
                image_token_id=self._image_token_id,
                video_token_id=self._video_token_id,
                pad_token_id=pad_id,
                align_multiple=align_mult,
            )
            if self._ep_pad_group is not None and os.environ.get("MOLT_EP_CP_PAD_SYNC", "1") == "1":
                cur_len = torch.tensor(int(packed_ids.size(1)), device=packed_ids.device, dtype=torch.long)
                dist.all_reduce(cur_len, op=dist.ReduceOp.MAX, group=self._ep_pad_group)
                extra_pad = int(cur_len.item()) - int(packed_ids.size(1))
                if extra_pad > 0:
                    packed_ids = F.pad(packed_ids, (0, extra_pad), value=pad_id)
                    rolled_sequences = F.pad(rolled_sequences, (0, extra_pad), value=pad_id)
                    packed_seq_ids = F.pad(packed_seq_ids, (0, extra_pad), value=0)
                    packed_pos_ids = _pad_mrope_positions(packed_pos_ids, extra_pad)
            pad_to_tokens = int(packed_ids.size(1))
            self._vlm_packed_len = packed_len
            sequences = packed_ids
            position_ids = packed_pos_ids
            forward_attention_mask = None
            attn_kwargs = {"_packed_seq_ids": packed_seq_ids}
            if len(doc_lens) > 1:
                import itertools
                cu = [0] + list(itertools.accumulate(doc_lens))
                attn_kwargs["packed_token_indices"] = torch.arange(
                    packed_len, device=packed_ids.device, dtype=torch.long
                )
                attn_kwargs["cu_seqlens"] = torch.tensor(
                    cu, device=packed_ids.device, dtype=torch.long
                )
            clean_mm = {k: v for k, v in mm_inputs.items() if k not in ("mm_token_type_ids", "token_type_ids")}
            if clean_mm and self._image_token_id is not None:
                tt = (packed_ids == self._image_token_id).to(torch.int32)
                if self._video_token_id is not None:
                    tt[packed_ids == self._video_token_id] = 2
                key = "mm_token_type_ids" if "image_grid_thw" in clean_mm else "token_type_ids"
                clean_mm[key] = tt
            mm_inputs = clean_mm
            cp1_vlm_pack_docs = doc_lens
        elif self.packing_samples and self.cp_size == 1:
            # cp1 real-token packing. CP is incompatible with packed sequences: cp>1
            # falls through to the padded branch, where the model-owned sharder
            # flattens the padded [B,S] batch to THD itself (from seq_lens).
            if self._ep_pad_group is not None:
                # Packed RL responses have rank-local token counts; grow them all to the
                # EP-group max so HybridEP's routing-map all-gather agrees on the shape.
                local_tokens = attention_mask.count_nonzero()
                dist.all_reduce(local_tokens, op=dist.ReduceOp.MAX, group=self._ep_pad_group)
                pad_to_tokens = int(local_tokens)
            sequences, position_ids, rolled_sequences, indices, attn_kwargs = pack_padded_batch(
                sequences, attention_mask, style=self._packing_style, pad_to_tokens=pad_to_tokens
            )
            forward_attention_mask = None
        elif (
            self.packing_samples
            and self.cp_size > 1
            and getattr(self, "is_vlm", False)
            and attention_mask is not None
            and batch > 1
        ):
            from molt.models.vlm_packing import pack_vlm_batch_for_cp

            if not hasattr(self.model, "prepare_model_inputs_for_cp"):
                raise RuntimeError(
                    "VLM packed CP requires AutoModel's prepare_model_inputs_for_cp hook."
                )
            align_env = os.environ.get("MOLT_SEQ_ALIGN", "1")
            align_mult = 2 * self.cp_size if align_env == "0" else (16 * self.cp_size if align_env == "1" else int(align_env))
            if align_mult % (2 * self.cp_size) != 0:
                align_mult = ((align_mult + 2 * self.cp_size - 1) // (2 * self.cp_size)) * (2 * self.cp_size)
            pad_id = getattr(getattr(self.model, "config", None), "pad_token_id", None) or 0
            (
                packed_ids,
                rolled_sequences,
                packed_pos_ids,
                packed_seq_ids,
                indices,
                packed_len,
            ) = pack_vlm_batch_for_cp(
                self.model,
                sequences,
                attention_mask,
                mm_inputs,
                image_token_id=self._image_token_id,
                video_token_id=self._video_token_id,
                pad_token_id=pad_id,
                align_multiple=align_mult,
            )
            if self._ep_pad_group is not None and os.environ.get("MOLT_EP_CP_PAD_SYNC", "1") == "1":
                cur_len = torch.tensor(int(packed_ids.size(1)), device=packed_ids.device, dtype=torch.long)
                dist.all_reduce(cur_len, op=dist.ReduceOp.MAX, group=self._ep_pad_group)
                extra_pad = int(cur_len.item()) - int(packed_ids.size(1))
                if extra_pad > 0:
                    from molt.models.vlm_packing import _pad_mrope_positions
                    packed_ids = F.pad(packed_ids, (0, extra_pad), value=pad_id)
                    rolled_sequences = F.pad(rolled_sequences, (0, extra_pad), value=pad_id)
                    packed_seq_ids = F.pad(packed_seq_ids, (0, extra_pad), value=0)
                    packed_pos_ids = _pad_mrope_positions(packed_pos_ids, extra_pad)
            self._vlm_packed_len = packed_len
            self._vlm_packed_aligned_len = int(packed_ids.size(1))
            forward_attention_mask = None
            clean_mm = {k: v for k, v in mm_inputs.items() if k not in ("mm_token_type_ids", "token_type_ids")}
            cp_batch = {
                "input_ids": packed_ids,
                "labels": rolled_sequences,
                "position_ids": packed_pos_ids,
                "_packed_seq_ids": packed_seq_ids,
                **clean_mm,
            }
        else:
            # THD CP flattens the batch to one token stream and TE asserts it divides by
            # 2 * cp_size (each rank takes two chunks for load balance), so pad before anything
            # derives from it — labels, VLM token-type ids, positions and the R3 ids must
            # describe the same rows — with the pad id the sharder masks by; the restore trims
            # the tail back off. round_robin needs none of this: its sharder pads the stream itself.
            is_thd_pack = self.packing_samples and not getattr(self, "is_vlm", False)
            if is_thd_pack and self.cp_size > 1 and attention_mask is not None:
                pad = -seqlen % (2 * self.cp_size)
                if pad:
                    pad_id = getattr(getattr(self.model, "config", None), "pad_token_id", None) or 0
                    sequences = F.pad(sequences, (0, pad), value=pad_id)
                    attention_mask = F.pad(attention_mask, (0, pad))
                    if position_ids is not None:  # None for VLMs: the CP hook builds mRoPE
                        position_ids = F.pad(position_ids, (0, pad))
                    if routed_experts is not None:
                        # -1 = "no captured routing", so RouterReplay keeps the live choice
                        routed_experts = F.pad(routed_experts, (0, pad), value=-1)

            if (
                attention_mask is not None
                and not is_thd_pack
                and (self.cp_size > 1 or (self._ep_pad_group is not None and os.environ.get("MOLT_EP_CP_PAD_SYNC", "1") == "1"))
            ):
                cur_seqlen = int(sequences.size(1))
                if self._ep_pad_group is not None and os.environ.get("MOLT_EP_CP_PAD_SYNC", "1") == "1":
                    ep_max_len = torch.tensor(cur_seqlen, device=sequences.device, dtype=torch.long)
                    dist.all_reduce(ep_max_len, op=dist.ReduceOp.MAX, group=self._ep_pad_group)
                    ep_pad = int(ep_max_len.item()) - cur_seqlen
                    if ep_pad > 0:
                        pad_id = getattr(getattr(self.model, "config", None), "pad_token_id", None) or 0
                        sequences = F.pad(sequences, (0, ep_pad), value=pad_id)
                        attention_mask = F.pad(attention_mask, (0, ep_pad), value=0)
                        if position_ids is not None:
                            position_ids = F.pad(position_ids, (0, ep_pad), value=0)
                        if routed_experts is not None:
                            routed_experts = F.pad(routed_experts, (0, ep_pad), value=-1)
                        cur_seqlen = int(sequences.size(1))
                # Align sequence length to a multiple of 16 * cp_size (default) so each CP rank's
                # local length is divisible by 16 (avoids Triton dual divisible/non-divisible
                # kernel specializations). Causal attention/GDN never reads trailing pad tokens,
                # and _restore_full_sequence trims back to original seqlen.
                align_env = os.environ.get("MOLT_SEQ_ALIGN", "1")
                if align_env != "0":
                    align_mult = 16 * self.cp_size if align_env == "1" else int(align_env)
                    if align_mult > 1 and align_mult % (2 * self.cp_size) != 0:
                        align_mult = ((align_mult + 2 * self.cp_size - 1) // (2 * self.cp_size)) * (2 * self.cp_size)
                    pad = -cur_seqlen % align_mult if align_mult > 1 else 0
                    if pad:
                        pad_id = getattr(getattr(self.model, "config", None), "pad_token_id", None) or 0
                        sequences = F.pad(sequences, (0, pad), value=pad_id)
                        attention_mask = F.pad(attention_mask, (0, pad), value=0)
                        if position_ids is not None:
                            position_ids = F.pad(position_ids, (0, pad), value=0)
                        if routed_experts is not None:
                            routed_experts = F.pad(routed_experts, (0, pad), value=-1)

            # https://github.com/OpenRLHF/OpenRLHF/issues/217
            rolled_sequences = torch.roll(sequences, shifts=-1, dims=1)
            forward_attention_mask = attention_mask

            if getattr(self, "is_vlm", False):
                if mm_inputs:
                    image_token_id = self._image_token_id
                    video_token_id = self._video_token_id
                    if image_token_id is None:
                        raise AttributeError(
                            f"VLM config {type(self._vlm_config).__name__} missing image token id "
                            "(expected one of: image_token_id, image_token_index, img_context_token_id)"
                        )
                    token_type_ids = (sequences == image_token_id).to(torch.int32)
                    if video_token_id is not None:
                        token_type_ids[sequences == video_token_id] = 2
                    # Detect silent vision drop: pixel_values present but no image-context
                    # tokens -> text-only logits while the rollout used vision (policy mismatch).
                    if "pixel_values" in mm_inputs and not getattr(self, "_warned_no_image_tokens", False):
                        n_img = int(token_type_ids.eq(1).sum().item())
                        if n_img == 0:
                            import logging as _logging

                            _logging.getLogger(__name__).warning(
                                f"VLM forward: pixel_values present but no image-context tokens "
                                f"(id={image_token_id}) found in sequences; visual features will "
                                f"be dropped. Check that rollout sequences preserve the image "
                                f"placeholder (collapse / dedup may have removed them)."
                            )
                            self._warned_no_image_tokens = True
                    key = "mm_token_type_ids" if "image_grid_thw" in mm_inputs else "token_type_ids"
                    mm_inputs[key] = token_type_ids
            elif position_ids is None:
                if attention_mask is None:
                    position_ids = torch.arange(seqlen, device=sequences.device).unsqueeze(0).expand(batch, -1)
                else:
                    position_ids = attention_mask.long().cumsum(-1) - 1
                    position_ids.masked_fill_(attention_mask == 0, 1)

            if self.cp_size > 1 and attention_mask is not None:
                # VLM + CP is model-owned: the model's `prepare_model_inputs_for_cp` hook
                # embeds + scatters vision and round-robin-shards the primary inside its own
                # forward; the sharder shards only the aux streams (labels/position_ids).
                # A VLM without the hook can't shard a vision sequence -> fail fast.
                if getattr(self, "is_vlm", False):
                    if not hasattr(self.model, "prepare_model_inputs_for_cp"):
                        raise RuntimeError(
                            "VLM + CP requires the model's AutoModel CP hook "
                            "(prepare_model_inputs_for_cp); this model lacks it — run with "
                            "cp_size=1 (use TP/EP for memory)."
                        )
                    # The hook runs block-diagonal CP for single trajectories too; apply the
                    # MOLT_BLOCKDIAG_* config here, not only on the first packed (B>1) batch.
                    from molt.models.vlm_packing import ensure_blockdiag_cp_varlen_configured

                    ensure_blockdiag_cp_varlen_configured()
                    # Fail fast when image-placeholder tokens are present but mm_inputs is empty
                    # (rollout dropped the image): get_rope_index would hit image_grid_thw=None
                    # and crash cryptically. Likely cause: a chat agent attaching images only at
                    # a literal <image> marker that a structured-content VLM already rendered away.
                    if not mm_inputs and self._image_token_id is not None:
                        n_img = int((sequences == self._image_token_id).sum().item())
                        if n_img:
                            raise RuntimeError(
                                f"VLM+CP: {n_img} image placeholder token(s) present but no "
                                "multimodal inputs — the rollout dropped the image. Structured-content "
                                "VLMs render <image> to a model placeholder, so agents that interleave "
                                "images at a literal <image> marker attach nothing. Fix the chat agent "
                                "(attach images marker-independently) or use the step runner (geo3k.py)."
                            )

                # One padded [B,S] batch for every CP model. round_robin (omni3/qwen3.6):
                # the sharder takes the aux streams and the model shards its own primary.
                # THD DSA (GLM): the sharder flattens [B,S] to [B*S] and contiguous-shards
                # from seq_lens, matching the recipe's fixed-length+padding CP.
                if is_thd_pack:
                    seq_lens = attention_mask.sum(-1, keepdim=True).to(torch.int32)
                    cp_batch = {
                        "input_ids": sequences,
                        "labels": rolled_sequences,
                        "position_ids": position_ids,
                        "seq_lens": seq_lens,
                        "seq_lens_padded": seq_lens.new_full(seq_lens.shape, sequences.size(1)),
                        "qkv_format": "thd",
                    }
                else:
                    cp_batch = {
                        "input_ids": sequences,
                        "attention_mask": attention_mask,
                        "labels": rolled_sequences,
                        **mm_inputs,
                    }

        # One model-owned sharder for every CP model: the padded [B,S] cp_batch built
        # above (round_robin attention_mask, or THD DSA seq_lens) is sharded here; the
        # gather in `_restore_full_sequence` inverts the layout back to [B,S].
        if cp_batch is not None:
            from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
            from nemo_automodel.components.utils.model_utils import filter_forward_kwargs

            self._cp_sharder = ContextParallelSharder(
                self.model,
                self.device_mesh,
                cp_batch,
                invoke_pre_embed=True,
                padding_token_id=getattr(getattr(self.model, "config", None), "pad_token_id", None) or 0,
            )
            cp_ctx_factory, cp_batch = self._cp_sharder.shard(cp_batch)
            position_ids = cp_batch.pop("position_ids", None)
            # The sharder pads `labels` with -100, which trips the CUDA gather bounds-check
            # when molt reuses them as log_probs_from_logits targets; clamp to a valid id
            # (trimmed after the gather anyway). IN-PLACE: the CP context shards this tensor
            # at context entry, so a copy would stay full-length and silently misalign.
            rolled_sequences = cp_batch.pop("labels").clamp_min_(0)
            forward_attention_mask = cp_batch.pop("attention_mask", None)
            sequences = cp_batch.pop("input_ids")
            # Residual = THD/media kwargs the sharder/hook produced (cu_seqlens, qkv_format,
            # _glm_dsa_cp_group, a nulled mm_token_type_ids, ...); keep only real forward
            # kwargs, matching AutoModel's recipe (filter_forward_kwargs before model(**batch)).
            mm_inputs = filter_forward_kwargs(self.model, cp_batch)
            cp_forward = True

        # No forward-level torch.autocast: FSDP2's MixedPrecisionPolicy already
        # casts managed params to bf16 for the forward, and an extra autocast would
        # force the fp32-kept MoE gate (gate_precision float32) into bf16 — its
        # degraded scores flip top-k routing vs the engine's fp32 router and inflate
        # vllm_kl on routing-sensitive MoE checkpoints.
        forward_ctx = cp_ctx_factory()
        if cp_context_stack is not None and cp_forward:
            # AutoModel CP train context installs backward hooks, so training
            # code keeps it alive until loss.backward() completes.
            cp_context_stack.enter_context(forward_ctx)
            forward_ctx = nullcontext()
        sdpa_ctx = _cp_sdpa_backend_ctx()
        if sdpa_ctx is not None:
            # Nested inside the CP context, which pins SDPA to [FLASH, EFFICIENT]; the
            # backend flags are process-global, so they must stay set through the
            # activation-checkpoint recompute that runs in backward.
            if cp_context_stack is not None:
                cp_context_stack.enter_context(sdpa_ctx)
            else:
                forward_ctx = _nested_ctx(forward_ctx, sdpa_ctx)
        if cp1_vlm_pack_docs is not None:
            from molt.models.b200_attn import cp1_vlm_pack_context

            pack_ctx = cp1_vlm_pack_context(cp1_vlm_pack_docs)
            if cp_context_stack is not None:
                cp_context_stack.enter_context(pack_ctx)
            else:
                forward_ctx = _nested_ctx(forward_ctx, pack_ctx)

        # R3: replay the rollout's per-token expert selection so the training router
        # picks the same experts (kills routing drift). Ids sharded to this rank's order.
        replay_ctx = nullcontext()
        if routed_experts is not None and getattr(self, "_num_routing_gates", 0) > 0:
            from nemo_automodel.components.moe.router_replay import RouterReplay

            targets = self._build_routing_targets(routed_experts, indices, cp_forward, pad_to_tokens)
            replay_ctx = RouterReplay.replay(targets)
            # Replay must stay active through the activation-checkpoint recompute in
            # backward, else the recompute reverts to the live router and disagrees with
            # the replayed forward (CheckpointError). Keep it on the caller's stack; the
            # no-grad old-logprob recompute passes no stack -> forward-only.
            if cp_context_stack is not None:
                cp_context_stack.enter_context(replay_ctx)
                replay_ctx = nullcontext()

        with forward_ctx:
            # Always pass sequences as keyword `input_ids`: some VLM forwards
            # declare `pixel_values` first positional, so a bare positional would
            # collide with it. Under CP the model embeds/scatters/shards input_ids
            # in its own forward (no caller-side pre-embed).
            forward_kwargs = dict(
                attention_mask=forward_attention_mask,
                position_ids=position_ids,
                input_ids=sequences,
                **attn_kwargs,
                **mm_inputs,
            )
            if output_hidden_states:
                forward_kwargs["output_hidden_states"] = True
            vision_token = None
            if (
                cp_forward
                and getattr(self, "is_vlm", False)
                and self.cp_size > 1
                and os.environ.get("MOLT_CP_VISION_SHARD", "1") == "1"
            ):
                try:
                    from nemo_automodel.components.distributed.cp_vision_frame_shard import (
                        CpVisionFrameShardingConfig,
                        reset_cp_vision_group,
                        set_cp_vision_group,
                    )

                    vision_token = set_cp_vision_group(
                        self.device_mesh["cp"].get_group(),
                        config=CpVisionFrameShardingConfig(enabled=True),
                        spans_only_cp=True,
                    )
                except ImportError:
                    vision_token = None
            try:
                with replay_ctx:
                    output = self.model(**forward_kwargs)
            finally:
                if vision_token is not None:
                    reset_cp_vision_group(vision_token)
        # AutoModel's custom MoE/LLM models (e.g. Qwen3MoeForCausalLM) return a
        # raw logits Tensor; HF returns a ModelOutput with `.logits`. Normalize.
        output = _normalize_output(output)
        output = attach_nemo_moe_aux_loss(output, self.model)
        return output, rolled_sequences, cp_forward, indices, batch, seqlen


_CP_SDPA_BACKENDS = {
    "cudnn": ("CUDNN_ATTENTION", "FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
    "flash": ("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
    # FLASH-priority with the CP ring's flash kernels routed to FA3 (molt.models.fa3).
    "fa3": ("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
}


def _install_fused_moe_norms(model: nn.Module, mode: str) -> None:
    """``MOLT_MOE_FUSED_NORMS``: swap the eager fp32 norms of AutoModel's Qwen3.5/3.6 MoE model for fused kernels.

    The dense Qwen3.5 model already uses AutoModel's compiled ``Qwen3_5Fused*`` norms; the MoE model keeps HF's
    eager ``Qwen3_5MoeRMSNormGated`` (GatedDeltaNet output norm) and ``Qwen3NextRMSNorm`` (q/k norms), whose
    unfused fp32 casts/pow/mean/mul (and their backward) dominate the MoE elementwise time. Classes are swapped
    in place, so parameters and FSDP sharding are untouched.

    * ``compiled``: AutoModel's ``Qwen3_5FusedRMSNormGated`` / ``Qwen3_5FusedRMSNorm`` (same rounding as eager).
    * ``fla``: FLA's Triton ``rms_norm_gated`` for the gated norm (fp32 throughout; vLLM's kernel is the same
      design) plus the compiled ``Qwen3_5FusedRMSNorm``.
    """
    from nemo_automodel.components.models.qwen3_5.layers import Qwen3_5FusedRMSNorm, Qwen3_5FusedRMSNormGated
    from nemo_automodel.components.models.qwen3_next.layers import Qwen3NextRMSNorm
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNormGated

    if mode == "compiled":
        gated_cls = Qwen3_5FusedRMSNormGated
    elif mode == "fla":
        gated_cls = type("FlaRMSNormGated", (Qwen3_5MoeRMSNormGated,), {"forward": _fla_rms_norm_gated_forward})
    else:
        raise ValueError(f"MOLT_MOE_FUSED_NORMS={mode!r}; expected 'compiled' or 'fla'")
    counts = {"gated": 0, "rms": 0}
    for module in model.modules():
        if type(module) is Qwen3_5MoeRMSNormGated:
            module.__class__ = gated_cls
            counts["gated"] += 1
        elif type(module) is Qwen3NextRMSNorm:
            module.__class__ = Qwen3_5FusedRMSNorm
            counts["rms"] += 1
    if not counts["gated"]:
        raise RuntimeError("MOLT_MOE_FUSED_NORMS: model has no Qwen3_5MoeRMSNormGated module to replace")
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(f"[FusedNorms] mode={mode}: {counts['gated']} gated norms, {counts['rms']} RMSNorms", flush=True)


def _fla_rms_norm_gated_forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    from fla.modules.fused_norm_gate import rms_norm_gated

    return rms_norm_gated(hidden_states, gate, self.weight, None, activation="swish", eps=self.variance_epsilon)


def _cp_sdpa_backend_ctx():
    """``MOLT_CP_SDPA_BACKEND``: SDPA kernel priority for the round-robin CP (torch ring) forward.

    ``cudnn`` puts cuDNN fused attention first (≈1.5x FA2 fwd+bwd at Qwen3.5's head_dim 256 on
    H100/H200); unset keeps AutoModel's [FLASH, EFFICIENT] choice. Packed (B>1) VLM batches use
    block-diagonal CP instead, whose kernel is MOLT_BLOCKDIAG_ATTN_BACKEND.
    """
    name = os.environ.get("MOLT_CP_SDPA_BACKEND", "")
    if not name:
        return None
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if name not in _CP_SDPA_BACKENDS:
        raise ValueError(f"MOLT_CP_SDPA_BACKEND={name!r}; expected one of {sorted(_CP_SDPA_BACKENDS)}")
    return sdpa_kernel([getattr(SDPBackend, b) for b in _CP_SDPA_BACKENDS[name]], set_priority=True)


@contextmanager
def _nested_ctx(outer, inner):
    with outer, inner:
        yield


def _install_fp32_residual(model: nn.Module) -> None:
    """Keep AutoModel dense Qwen3.5's residual stream in fp32 while linear/attn sublayers stay bf16.

    Replaces each decoder block's FSDP2 ``MixedPrecisionPolicy.cast_forward_inputs`` with ``False``,
    promotes ``embed_tokens`` output to fp32, keeps rotary cos/sin in ``compute_dtype``, and wraps
    ``Qwen3_5FusedRMSNorm.forward`` so normalized outputs round once to ``weight.dtype`` while the
    accumulated residual stream stays fp32.
    """
    import dataclasses
    import importlib

    inner = getattr(model, "model", None)
    backbone = getattr(inner, "language_model", inner)
    if type(backbone).__name__ != "Qwen3_5DenseTextBackbone":
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                f"[Precision] MOLT_FP32_RESIDUAL=1 skipped: expected Qwen3_5DenseTextBackbone, got {type(backbone).__name__}",
                flush=True,
            )
        return
    layers = getattr(backbone, "layers", None)
    if not layers:
        return
    first_block = next(iter(layers.values()))
    if not hasattr(first_block, "_get_fsdp_state"):
        return
    compute_dtype = first_block._get_fsdp_state()._mp_policy.param_dtype
    if compute_dtype in (None, torch.float32):
        return
    for block in layers.values():
        state = block._get_fsdp_state()
        state._mp_policy = dataclasses.replace(state._mp_policy, cast_forward_inputs=False)

    embed = backbone.embed_tokens
    if not getattr(embed.forward, "_molt_fp32_residual", False):
        orig_lookup = embed.forward

        def fp32_embed(input_ids):
            return orig_lookup(input_ids).float()

        fp32_embed._molt_fp32_residual = True
        embed.forward = fp32_embed

    rotary_emb = backbone.rotary_emb
    if not getattr(rotary_emb.forward, "_molt_fp32_residual", False):
        orig_rotate = rotary_emb.forward

        def compute_dtype_rotary(x, position_ids):
            cos, sin = orig_rotate(x, position_ids)
            return cos.to(compute_dtype), sin.to(compute_dtype)

        compute_dtype_rotary._molt_fp32_residual = True
        rotary_emb.forward = compute_dtype_rotary

    q35_layers = importlib.import_module("nemo_automodel.components.models.qwen3_5.layers")
    orig_norm = q35_layers.Qwen3_5FusedRMSNorm.forward
    if not getattr(orig_norm, "_molt_fp32_residual", False):

        def fp32_stream_norm(self, x, residual=None):
            result = orig_norm(self, x, residual)
            summed, normed = (None, result) if residual is None else result
            if normed.dtype == torch.float32 and self.weight.dtype != torch.float32:
                normed = normed.to(self.weight.dtype)
            return normed if residual is None else (summed, normed)

        fp32_stream_norm._molt_fp32_residual = True
        q35_layers.Qwen3_5FusedRMSNorm.forward = fp32_stream_norm

    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(
            f"[Precision] Enabled native fp32 residual stream across {len(layers)} Qwen3.5 layers (sublayer compute={compute_dtype})",
            flush=True,
        )


def _sac_attention_save_ops() -> set:
    """Return all SDPA / FA2 / FA3 / cuDNN attention ops saved by ``MOLT_SAC_SAVE_ATTN=1``.

    Also registers PyTorch profiler range ops in ``SAC_IGNORED_OPS`` so asymmetric
    profiler markers between forward and recompute never break selective AC.
    """
    from torch.utils.checkpoint import SAC_IGNORED_OPS

    from molt.models.b200_attn import attention_save_ops as b200_ops
    from molt.models.fa3 import attention_save_ops as fa3_ops

    SAC_IGNORED_OPS.update({
        torch.ops.profiler._record_function_enter_new.default,
        torch.ops.profiler._record_function_exit._RecordFunction,
    })
    return fa3_ops() | b200_ops()


def _make_sac_attn_full_ac(ac_mod):
    """Full-attention SDPA/FA3-only Selective AC (MOLT_SAC_SAVE_ATTN=1), 100% FSDP2-safe.

    Applies Selective AC ONLY to full-attention decoder layers (skipping GDN layers whose
    ``_fp32_params`` have inner FSDP hooks and keeping ViT blocks full-AC'd to prevent
    28-48 GiB visual activation leaks):
      - Full-attention layers save ONLY the SDPA/FA2/FA3/cuDNN kernel outputs (~0.8-1.0 GiB/layer)
        and recompute projections/norms/RoPE/MLP -> 0% quadratic O(S^2) attention recompute.
      - GDN layers and ViT vision blocks use AutoModel's standard full-layer AC.
    """
    import functools

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    orig_apply = ac_mod.apply_full_layer_checkpointing_to_layers
    save_ops: set = set()

    def policy(ctx, func, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if func in save_ops else CheckpointPolicy.PREFER_RECOMPUTE

    def contexts():
        f1, r1 = ac_mod.sdpa_backend_snapshot_context_fn()
        f2, r2 = create_selective_checkpoint_contexts(policy)
        return _nested_ctx(f1, f2), _nested_ctx(r1, r2)

    def apply(model, layers):
        save_ops.update(_sac_attention_save_ops())
        attn_ctx_fn = functools.partial(ac_mod.transformer_engine_attention_backend_snapshot_context_fn, contexts)
        sac_limit_raw = os.environ.get("MOLT_SAC_NUM_LAYERS", "").strip()
        sac_limit = int(sac_limit_raw) if sac_limit_raw else None
        full_ac_layers = []
        n_attn_saved = 0
        n_vit_full = 0
        for index, layer in enumerate(layers):
            if "Vision" in type(layer).__name__:
                # Always keep ViT blocks full-AC'd (never drop them — 28-48 GiB visual activation savings!)
                full_ac_layers.append(layer)
                n_vit_full += 1
                continue
            if getattr(layer, "self_attn", None) is not None and (sac_limit is None or n_attn_saved < sac_limit):
                if not isinstance(layer, ac_mod.CheckpointWrapper):
                    wrapped = checkpoint_wrapper(
                        layer,
                        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                        context_fn=attn_ctx_fn,
                        preserve_rng_state=False,
                    )
                    if not ac_mod._replace_child_module(model, layer, wrapped):
                        raise RuntimeError("Could not replace full-attn layer with SDPA-only SAC wrapper.")
                    layers[index] = wrapped
                n_attn_saved += 1
            else:
                full_ac_layers.append(layer)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                f"[SAC] {n_attn_saved} full-attn layers SDPA-only SAC (~1GiB/L) + "
                f"{len(full_ac_layers) - n_vit_full} LLM + {n_vit_full} ViT layers full AC",
                flush=True,
            )
        if full_ac_layers:
            return orig_apply(model, full_ac_layers)
        return None

    return apply


def _make_sac_attn_moe_ac(ac_mod, orig_moe_apply_ac):
    """MoE full-attention SDPA/FA3-only Selective AC (MOLT_SAC_SAVE_ATTN=1).

    Wraps only full-attention MoE decoder blocks (``layer.self_attn is not None``) with SDPA-only
    SAC (saving only SDPA/FA2/FA3/cuDNN kernel outputs ~1 GiB/layer, recomputing Q/K/V/O + MoE FFN),
    then marks them ``_nemo_disable_activation_checkpointing = True`` so AutoModel's ``apply_ac``
    full-ACs all remaining GDN+MoE decoder layers and ViT blocks.
    """
    import functools

    from nemo_automodel.shared.model_utils import iter_transformer_and_mtp_blocks
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    save_ops: set = set()

    def policy(ctx, func, *args, **kwargs):
        return CheckpointPolicy.MUST_SAVE if func in save_ops else CheckpointPolicy.PREFER_RECOMPUTE

    def contexts():
        f1, r1 = ac_mod.sdpa_backend_snapshot_context_fn()
        f2, r2 = create_selective_checkpoint_contexts(policy)
        return _nested_ctx(f1, f2), _nested_ctx(r1, r2)

    def apply(model, *a, **kw):
        save_ops.update(_sac_attention_save_ops())
        attn_ctx_fn = functools.partial(ac_mod.transformer_engine_attention_backend_snapshot_context_fn, contexts)
        sac_limit_raw = os.environ.get("MOLT_SAC_NUM_LAYERS", "").strip()
        sac_limit = int(sac_limit_raw) if sac_limit_raw else None
        n_sac = 0
        n_full = 0
        for parent, name, blk in iter_transformer_and_mtp_blocks(model):
            if getattr(blk, "_nemo_disable_activation_checkpointing", False):
                continue
            if getattr(blk, "self_attn", None) is not None and (sac_limit is None or n_sac < sac_limit):
                if not isinstance(blk, ac_mod.CheckpointWrapper):
                    wrapped = checkpoint_wrapper(
                        blk,
                        checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                        context_fn=attn_ctx_fn,
                        preserve_rng_state=False,
                    )
                    parent._modules[name] = wrapped
                    wrapped._nemo_disable_activation_checkpointing = True
                n_sac += 1
            else:
                n_full += 1
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                f"[SAC-MoE] {n_sac} full-attn MoE layers SDPA-only SAC (~1GiB/L) + "
                f"{n_full} GDN+MoE layers full AC",
                flush=True,
            )
        return orig_moe_apply_ac(model, *a, **kw)

    return apply


def _compile_decoder_layers(model: nn.Module) -> None:
    """``MOLT_TORCH_COMPILE_LAYERS=1``: compile decoder layers (or MLPs) with torch.compile."""
    from nemo_automodel.shared.model_utils import iter_transformer_and_mtp_blocks

    n = 0
    for _, _, blk in iter_transformer_and_mtp_blocks(model):
        blk.compile()
        n += 1
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        print(f"[Compile] torch.compile applied to {n} decoder blocks", flush=True)
