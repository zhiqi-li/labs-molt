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

import gc
import os
import socket
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import fields
from typing import Dict, List, Optional

import ray
import torch
import torch.distributed
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from molt.models import Actor, PolicyLoss, agg_loss
from molt.models.utils import compute_approx_kl, masked_mean, mismatch_metrics, split_moe_aux_loss
from molt.trainer.algorithm.experience import Experience, get_model_parallel_size
from molt.trainer.fsdp import FsdpStrategy
from molt.trainer.fsdp.refit import gather_full_param
from molt.trainer.hot_reload import apply_actor_lr_update
from molt.utils import get_tokenizer
from molt.utils.distributed_util import stateless_init_process_group, torch_dist_barrier_and_cuda_sync
from molt.utils.logging_utils import init_logger
from molt.utils.vlm_utils import merge_mm_train_inputs

from ..algorithm import NaiveReplayBuffer
from .actor_group import BaseModelActor

logger = init_logger(__name__)


def _skip_tied_lm_head(config, name: str) -> bool:
    """Whether to skip broadcasting this weight to vLLM as a redundant tied lm_head.

    Tied-embedding models share lm_head with embed_tokens; vLLM receives the shared
    weight through embed_tokens, so a separate lm_head.weight update is redundant and
    would form an empty "loaded 0 of N" refit batch. Exact-match only (``lm_head.weight``)
    so nested/auxiliary heads like ``mtp.lm_head.weight`` are still sent.
    """
    return bool(getattr(config, "tie_word_embeddings", False)) and name == "lm_head.weight"


def _lora_merge_map(model: torch.nn.Module, sd: dict) -> dict:
    """Map each LoRA base weight to ``(A key, B key, scale)`` for the vLLM refit merge.

    Keyed by state-dict names: activation checkpointing wraps layers in ``CheckpointWrapper``,
    which appears in ``named_modules()`` but is stripped from ``state_dict()`` keys, so a
    module-name map would never match and the adapters would never reach vLLM.
    """
    from nemo_automodel.shared.parameter_names import canonical_parameter_fqn

    # scale comes from the patched module itself (LinearLoRA.scale = alpha / dim).
    scales = {
        canonical_parameter_fqn(name): float(mod.scale)
        for name, mod in model.named_modules()
        if getattr(mod, "lora_A", None) is not None and getattr(mod, "lora_B", None) is not None
    }
    merge = {}
    for name in sd:
        if not name.endswith(".lora_A.weight"):
            continue
        base = name[: -len(".lora_A.weight")]
        b_name, w_name = f"{base}.lora_B.weight", f"{base}.weight"
        if base not in scales or b_name not in sd or w_name not in sd:
            raise RuntimeError(
                f"Refit: LoRA adapter {name!r} has no matching module or base/B weight; its delta "
                "would be dropped and vLLM would keep the frozen base. Refusing to diverge silently."
            )
        merge[w_name] = (name, b_name, scales[base])
    return merge


class PolicyTrainer:
    """Owns actor-side policy optimization on each Ray/FSDP worker."""

    def __init__(
        self,
        strategy,
        actor: Actor,
        actor_optim: Optimizer,
        actor_scheduler,
        micro_train_batch_size: int = 8,
        buffer_limit: int = 0,
        buffer_cpu_offload: bool = True,
        tokenizer=None,
        dataloader_pin_memory: bool = True,
        vllm_engines: List = None,
        **kwargs,
    ):
        """Policy trainer for Ray actor workers. ``vllm_engines`` are the rollout engines the
        trained weights are broadcast to; the actor itself never generates."""
        self.strategy = strategy
        self.args = strategy.args
        # MOLT_DEFER_GRAD_SYNC=1 → defer the FSDP grad reduce-scatter to the last
        # microbatch of the accumulation window (AutoModel's get_sync_ctx /
        # defer_fsdp_grad_sync default: ~1 reduce-scatter/step instead of one per
        # microbatch). Mathematically identical (reduce-scatter is linear over the
        # accumulated grad). Default ON to align with AutoModel's default; it trades
        # comm for higher peak memory, so set =0 for memory-bound runs that OOM.
        self._defer_grad_sync = os.environ.get("MOLT_DEFER_GRAD_SYNC", "1") == "1"
        self.tokenizer = tokenizer
        self.dataloader_pin_memory = dataloader_pin_memory

        self.actor = actor
        self.actor_optim = actor_optim
        self.actor_scheduler = actor_scheduler
        self.vllm_engines = vllm_engines
        self.max_epochs = self.args.train.max_epochs

        self.actor_loss_fn = PolicyLoss(
            clip_eps_low=self.args.actor.eps_clip_low_high[0],
            clip_eps_high=self.args.actor.eps_clip_low_high[1],
            dual_clip=self.args.actor.dual_clip,
            loss_mode=self.args.actor.loss_mode,
            is_correction_level=self.args.algo.advantage.is_correction_level,
            is_correction_mode=self.args.algo.advantage.is_correction_mode,
            is_correction_threshold=(
                self.args.algo.advantage.is_correction_threshold
                if self.args.algo.advantage.is_correction_level != "off"
                else None
            ),
            loss_agg_mode=self.args.actor.loss_agg_mode,
            is_correction_gating=self.args.algo.advantage.is_correction_gating,
            score_centering=self.args.algo.advantage.score_centering_top_k > 0,
        )

        # Add the MoE router load-balancing aux loss only when its coefficient is set.
        self.aux_loss = self.args.actor.aux_loss_coef > 1e-8

        self.replay_buffer = NaiveReplayBuffer(
            micro_train_batch_size,
            buffer_limit,
            buffer_cpu_offload,
            dynamic_batch=self.args.train.dynamic_batch_enable,
        )

        # Init torch group for weights sync (NCCL only — async-split topology
        # has actor and vLLM on different nodes, so CUDA IPC is not applicable).
        backend = getattr(self.strategy.args.vllm, "sync_backend", "nccl")
        if self.vllm_engines is not None and torch.distributed.get_rank() == 0:
            self._init_vllm_sync_group(backend)

        # AutoModel's MFU calculator (owns the per-arch FLOP model + device-peak
        # table); None if AutoModel/arch unsupported -> we then report memory only.
        self._mfu = None
        try:
            from nemo_automodel._transformers.mfu import AutoMFU

            self._mfu = AutoMFU.from_config(self.actor.model, device=torch.cuda.get_device_name())
        except Exception as exc:
            logger.warning(f"perf: MFU unavailable ({exc!r}); reporting memory only.")

        torch_dist_barrier_and_cuda_sync()

    def set_actor_lr(self, lr: float) -> float:
        """Hot-reload actor optimizer LR and scheduler base_lrs at a step boundary."""
        effective_lr = apply_actor_lr_update(self.actor_optim, self.actor_scheduler, lr)
        if hasattr(self.args, "actor") and hasattr(self.args.actor, "adam"):
            self.args.actor.adam.lr = float(lr)
        return effective_lr

    def update_is_correction(
        self,
        *,
        is_correction_mode: Optional[str] = None,
        is_correction_threshold: Optional[list] = None,
    ):
        """Hot-reload PolicyLoss IS correction mode and/or threshold atomically."""
        mode, threshold = self.actor_loss_fn.update_is_correction(
            is_correction_mode=is_correction_mode,
            is_correction_threshold=is_correction_threshold,
        )
        if hasattr(self.args, "algo") and hasattr(self.args.algo, "advantage"):
            self.args.algo.advantage.is_correction_mode = mode
            self.args.algo.advantage.is_correction_threshold = list(threshold) if threshold is not None else None
        return mode, threshold

    def _init_vllm_sync_group(self, backend: str):
        """Create a torch process group between trainer rank 0 and all vLLM engine ranks.

        Layout example (3 engines, TP=4):
            [    0,      1, 2, 3, 4,  5, 6, 7, 8,  9, 10, 11, 12]
            |train rank|  engine-0  |  engine-1  |   engine-2   |

        One rank per vLLM worker GPU, so an engine occupies
        `tensor_parallel_size * pipeline_parallel_size * data_parallel_size` consecutive ranks; a
        TP/PP group spanning nodes still contributes one rank per GPU. The packed
        broadcast reaches every worker; each loads only the shards/experts/PP-stage
        layers it owns (vLLM's name-based load_weights skips the rest). FSDP2/TP
        params are materialized before broadcasting.
        """
        master_address = ray._private.services.get_node_ip_address()
        with socket.socket() as sock:
            sock.bind(("", 0))
            master_port = sock.getsockname()[1]

        vllm_num_engines = self.strategy.args.vllm.num_engines
        vllm_tensor_parallel_size = self.strategy.args.vllm.tensor_parallel_size
        vllm_pipeline_parallel_size = getattr(self.strategy.args.vllm, "pipeline_parallel_size", 1)
        vllm_data_parallel_size = getattr(self.strategy.args.vllm, "data_parallel_size", 1)
        # One rank per vLLM worker GPU. DP replicates the full (EP-sharded) model,
        # so every replica's TP*PP workers take the weight broadcast too.
        engine_world = vllm_tensor_parallel_size * vllm_pipeline_parallel_size * vllm_data_parallel_size
        world_size = vllm_num_engines * engine_world + 1

        group_name = "molt"
        refs = [
            engine.init_process_group.remote(
                master_address,
                master_port,
                i * engine_world + 1,
                world_size,
                group_name,
                backend=backend,
            )
            for i, engine in enumerate(self.vllm_engines)
        ]
        self._model_update_group = stateless_init_process_group(
            master_address, master_port, 0, world_size, torch.cuda.current_device()
        )

        ray.get(refs)

    def _record_status(self, status, status_list, pbar):
        metrics = status["metrics"]
        weights = status["weights"]
        n_tokens = status["num_action_tokens"]
        n_samples = status["num_samples"]

        # Weighted mean of each metric across DP ranks: scale this rank's value by
        # its local token/sample count, all-reduce the weighted sums together with
        # the counts (carried as "_num_*" so they ride the same reduce), then divide
        # by the reduced totals. weight is None means "report as-is" (e.g. lr) -> kept
        # out of the reduce in last_metrics.
        reduced_status = {"_num_action_tokens": n_tokens, "_num_samples": n_samples}
        last_metrics = {}
        for k, value in metrics.items():
            weight = weights[k]
            if weight is None:
                last_metrics[k] = value
                continue
            scale = n_tokens if weight == "token" else n_samples
            reduced_status[k] = (
                value.float().mean().item() * scale if isinstance(value, torch.Tensor) else value * scale
            )

        reduced_status = self.strategy.all_reduce(reduced_status)

        # n_tokens/n_samples above were this rank's local counts; these are the
        # cross-rank totals that serve as the weighted-mean denominators.
        total_tokens = reduced_status.pop("_num_action_tokens")
        total_samples = reduced_status.pop("_num_samples")
        merged_status = {}
        for k, value in reduced_status.items():
            denom = total_tokens if weights[k] == "token" else total_samples
            merged_status[k] = value / denom

        merged_status.update(last_metrics)
        merged_status["_num_samples"] = total_samples
        merged_status["_num_action_tokens"] = total_tokens
        merged_status["_weights"] = weights

        short_status = {
            "act_loss": merged_status["policy_loss"],
            "reward": merged_status.get("reward", 0),
            "return": merged_status.get("return", 0),
            "gen_len": merged_status.get("response_length", 0),
            "tot_len": merged_status.get("total_length", 0),
            "kl": merged_status.get("kl", 0),
            "act_lr": merged_status.get("actor_lr", 0),
            "grad_norm": merged_status.get("actor_grad_norm", 0),
        }
        if "entropy_loss" in merged_status:
            short_status["ent_loss"] = merged_status["entropy_loss"]

        status_list.append(merged_status)
        pbar.set_postfix(short_status)

    def policy_train(self, kl_ctl: float):
        # MOLT_TORCH_PROFILE_STEP=N: wrap the N-th (1-based) policy_train call in torch.profiler and
        # write a CUDA-time kernel table per rank (+ rank-0 chrome trace) to MOLT_TORCH_PROFILE_DIR.
        self._policy_train_calls = getattr(self, "_policy_train_calls", 0) + 1
        prof_step = int(os.environ.get("MOLT_TORCH_PROFILE_STEP", "0") or "0")
        if prof_step <= 0 or self._policy_train_calls != prof_step:
            return self._policy_train(kl_ctl)
        out_dir = os.environ.get("MOLT_TORCH_PROFILE_DIR", "/tmp/molt-torch-profile")
        os.makedirs(out_dir, exist_ok=True)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts, record_shapes=False) as prof:
            result = self._policy_train(kl_ctl)
            torch.cuda.synchronize()
        table = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=80, max_name_column_width=90)
        with open(os.path.join(out_dir, f"kernels_rank{rank}.txt"), "w") as f:
            f.write(table)
        if rank == 0:
            prof.export_chrome_trace(os.path.join(out_dir, "trace_rank0.json"))
        return result

    def _policy_train(self, kl_ctl: float):
        # replay buffer may be empty at first, we should rebuild at each training
        if self.args.train.dynamic_batch_enable:
            self.replay_buffer.setup_dynamic_batch(self.strategy)

        should_shuffle = get_model_parallel_size(self.args) <= 1 and not self.args.train.dynamic_batch_enable
        dataloader = DataLoader(
            self.replay_buffer,
            batch_size=self.replay_buffer.sample_batch_size,
            shuffle=should_shuffle,
            drop_last=True,
            pin_memory=self.dataloader_pin_memory,
            collate_fn=self.replay_buffer.collate_fn,
        )
        device = torch.cuda.current_device()

        # Perf accounting: peak memory + FLOPs/MFU for this optimization phase.
        torch.cuda.reset_peak_memory_stats(device)
        perf_t0 = time.time()
        local_seq_count = 0.0
        local_token_sum = 0.0

        status_list = []
        status_mean = {}
        for epoch in range(self.max_epochs):
            pbar = tqdm(
                dataloader,
                desc=f"Train epoch [{epoch + 1}/{self.max_epochs}]",
                disable=not self.strategy.is_rank_0(),
            )
            dynamic = self.args.train.dynamic_batch_enable
            force_on_policy = self.args.train.force_on_policy
            accum_steps = self.strategy.accumulated_gradient
            max_steps = len(dataloader)
            if force_on_policy and not dynamic:
                # On-policy: the whole rollout is ONE accumulation window —
                # accumulate every microbatch and step once at the end, so the
                # update is computed from exactly the data the current weights
                # generated. max_epochs is asserted == 1, so this is one step.
                accum_steps = max(max_steps, 1)
            elif not dynamic:
                # Only run complete accumulation windows; partial windows leave
                # gradients live because optimizer_step() has not stepped yet.
                remainder = max_steps % accum_steps
                if remainder:
                    max_steps -= remainder
                    self.strategy.print(
                        f"[PolicyRL] dropping {remainder} trailing actor microbatches "
                        f"(< grad_accum={accum_steps}) to avoid partial gradients."
                    )
            # slime global token-mean: every microbatch of one optimizer-step
            # batch ("window") shares a single token denominator summed over all
            # its microbatches and all DP ranks. Buffer the window, count its
            # action tokens on the full pre-CP mask, then run its microbatches.
            window = []
            for step, experience in enumerate(pbar):
                if step >= max_steps:
                    break
                window.append(experience)
                if dynamic:
                    window_end = bool(self.replay_buffer.dynamic_optimizer_step[step])
                else:
                    window_end = len(window) == accum_steps
                if not window_end:
                    continue
                local_tokens = sum(exp.action_mask.sum() for exp in window)
                batch_num_tokens = self.strategy.global_token_count(local_tokens)
                # The seq-mean aggregation modes divide by the window's global
                # SEQUENCE count instead; reduce it the same way as the token count.
                batch_num_seqs = None
                if self.actor_loss_fn.loss_agg_mode != "token-mean":
                    local_seqs = torch.tensor(sum(exp.action_mask.shape[0] for exp in window))
                    batch_num_seqs = self.strategy.global_token_count(local_seqs)
                # prompt-mean-token-mean divides every sequence by its PROMPT's action tokens in
                # the whole window (all microbatches, all DP ranks; prompts = group ids) and the
                # window by its prompt count, which here takes the place of the sequence count.
                prompt_token_counts = [None] * len(window)
                if self.actor_loss_fn.loss_agg_mode == "prompt-mean-token-mean":
                    local_counts: Dict[str, float] = {}
                    for exp in window:
                        for key, n in zip(exp.group_ids, exp.action_mask.sum(dim=-1).tolist(), strict=True):
                            local_counts[key] = local_counts.get(key, 0.0) + n
                    counts = self.strategy.global_prompt_token_counts(local_counts)
                    batch_num_seqs = torch.tensor(float(sum(n > 0 for n in counts.values())))
                    prompt_token_counts = [
                        torch.tensor([counts[key] for key in exp.group_ids], device=device) for exp in window
                    ]
                for idx, exp in enumerate(window):
                    exp.to_device(device)
                    # Full per-sequence lengths drive the FLOP estimate (forward
                    # processes the whole sequence, not just action tokens).
                    seqlens = exp.attention_mask.sum(dim=-1)
                    local_seq_count += float(seqlens.numel())
                    local_token_sum += float(seqlens.sum())
                    is_optimizer_step = idx == len(window) - 1
                    status = self.training_step(
                        exp,
                        kl_ctl,
                        batch_num_tokens,
                        len(window),
                        is_optimizer_step,
                        batch_num_seqs,
                        prompt_token_counts[idx],
                    )
                    self._record_status(status, status_list, pbar)
                    if force_on_policy and self.replay_buffer.cpu_offload:
                        # The window spans the whole rollout; offload each
                        # microbatch back to CPU after use so peak GPU holds one
                        # microbatch, not the entire buffer (matters for VLM).
                        exp.to_device(torch.device("cpu"))
                window = []
            assert not window, "actor train window not flushed at epoch end"

        if status_list:
            for k in set().union(*(s.keys() for s in status_list)):
                if k in ("_num_samples", "_num_action_tokens", "_weights"):
                    continue
                # Average over the microbatches that report k: grad_norm exists on optimizer-step
                # microbatches only, and an env info key set on some samples only (e.g. a failure
                # code) is absent from microbatches without such samples -- zero-filling would bias
                # both toward 0.
                present = [s for s in status_list if k in s]
                if k == "actor_grad_norm":
                    status_mean[k] = sum(s[k] for s in present) / len(present)
                elif k == "actor_lr":
                    status_mean[k] = present[-1][k]
                else:
                    n = "_num_action_tokens" if present[0]["_weights"].get(k) == "token" else "_num_samples"
                    status_mean[k] = sum(s[k] * s[n] for s in present) / sum(s[n] for s in present)

        _prof_total = time.time() - perf_t0
        if os.environ.get("MOLT_PROFILE_PHASES", "0") == "1" and self.strategy.is_rank_0():
            _pt = getattr(self, "_phase_timers", {})
            print(
                f"[PHASE_PROFILE] total={_prof_total:.3f}s n_mb={int(_pt.get('n_mb',0))} "
                f"fwd={_pt.get('fwd',0):.3f}s bwd={_pt.get('bwd',0):.3f}s optim={_pt.get('optim',0):.3f}s "
                f"| fwd_submods: vit={_pt.get('vit',0):.3f}s gdn={_pt.get('gdn',0):.3f}s "
                f"attn={_pt.get('attn',0):.3f}s moe={_pt.get('moe',0):.3f}s lm_head={_pt.get('lm_head',0):.3f}s",
                flush=True,
            )
            self._phase_timers = {}
        status_mean.update(
            self.strategy.compute_perf_metrics(self._mfu, local_seq_count, local_token_sum, _prof_total)
        )
        return status_mean

    def training_step(
        self,
        experience: Experience,
        kl_ctl: float,
        batch_num_tokens: torch.Tensor,
        num_microbatches: int,
        is_optimizer_step: bool,
        batch_num_seqs: Optional[torch.Tensor] = None,
        prompt_token_counts: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        self.actor.train()
        _prof = os.environ.get("MOLT_PROFILE_PHASES", "0") == "1" and self.strategy.is_rank_0()
        _t_fwd0 = time.perf_counter()
        if _prof:
            _pt = self.__dict__.setdefault("_phase_timers", {})
            _pt["n_mb"] = _pt.get("n_mb", 0) + 1
            if not getattr(self, "_submod_hooks_installed", False):
                self._submod_hooks_installed = True
                def _hook(cat):
                    st = {}
                    def _pre(m, inp):
                        if torch.is_grad_enabled():
                            torch.cuda.synchronize()
                            st["t"] = time.perf_counter()
                    def _post(m, inp, out):
                        if "t" in st:
                            torch.cuda.synchronize()
                            t0 = st.pop("t")
                            p = self.__dict__.setdefault("_phase_timers", {})
                            p[cat] = p.get(cat, 0.0) + (time.perf_counter() - t0)
                    return _pre, _post
                for nm, mod in self.actor.model.named_modules():
                    if nm.endswith(".visual") or nm == "visual":
                        a, b = _hook("vit"); mod.register_forward_pre_hook(a); mod.register_forward_hook(b)
                    elif nm.endswith(".linear_attn"):
                        a, b = _hook("gdn"); mod.register_forward_pre_hook(a); mod.register_forward_hook(b)
                    elif nm.endswith(".self_attn"):
                        a, b = _hook("attn"); mod.register_forward_pre_hook(a); mod.register_forward_hook(b)
                    elif nm.endswith(".mlp") and ".layers." in nm:
                        a, b = _hook("moe"); mod.register_forward_pre_hook(a); mod.register_forward_hook(b)
                    elif nm == "lm_head" or nm.endswith(".lm_head"):
                        a, b = _hook("lm_head"); mod.register_forward_pre_hook(a); mod.register_forward_hook(b)
            torch.cuda.synchronize()
            _t_fwd0 = time.perf_counter()

        sequences = experience.sequences
        action_mask = experience.action_mask
        attention_mask = experience.attention_mask
        old_action_log_probs = experience.action_log_probs
        advantages = experience.advantages
        base_action_log_probs = experience.base_action_log_probs
        rollout_log_probs = experience.rollout_log_probs

        # Stage 1: prepare tensors and optional multimodal inputs.
        multimodal_inputs = {}
        if experience.mm_train_inputs and getattr(self.actor, "is_vlm", False):
            multimodal_inputs = merge_mm_train_inputs(experience.mm_train_inputs, sequences.device)

        # AutoModel CP train context must cover both forward and backward.
        cp_context_stack = ExitStack()

        # Stage 2: forward actor. CP is only an implementation detail here:
        # log-probs are restored to the dense token axis before losses run.
        # The loss uses slime's global token-mean: batch_num_tokens is the action
        # token count of the whole optimizer-step batch (all microbatches, all DP
        # ranks), so FSDP's dp_cp reduce-scatter cannot bias gradients toward DP
        # shards with fewer action tokens. The dp_size scale stays DP-only (CP ranks share the
        # sample); the CP gather's sum-backward already offsets FSDP's extra dp_cp averaging.
        loss_data_parallel_size = self.strategy.dp_size
        # Score centering: the sampler head is stored seq-last (B, k, T-1) like routed_experts; the
        # actor and the loss take it step-major (B, T-1, k) next to the log-probs.
        rollout_top_ids = rollout_top_log_probs = None
        if experience.rollout_top_ids is not None:
            rollout_top_ids = experience.rollout_top_ids.permute(0, 2, 1)
            rollout_top_log_probs = experience.rollout_top_log_probs.permute(0, 2, 1)
        model_output = self.actor(
            sequences,
            action_mask,
            attention_mask=attention_mask,
            cp_context_stack=cp_context_stack,
            # entropy_coef=0.0 disables the entropy term in loss. Skip the
            # entropy forward path entirely in that case.
            return_entropy=bool(self.args.actor.entropy_coef),
            # R3: replay the rollout's expert selection (None when routing replay off).
            routed_experts=experience.routed_experts,
            # Score centering: also score the sampler's top-k ids in the same pass (None otherwise).
            top_ids=rollout_top_ids,
            **multimodal_inputs,
        )
        action_log_probs = model_output["action_log_probs"]
        if old_action_log_probs is None:
            # force_on_policy: experience_maker skipped the redundant old-logprob forward.
            # The batch is trained for one on-policy step, so old == this forward -> PPO
            # ratio 1 -> REINFORCE gradient; the IS correction still runs vs rollout_log_probs.
            # Taking old FROM this forward also guarantees old and action share the exact
            # R3-replayed routing (they are the same forward) — the importance ratio needs
            # both log-probs computed under the rollout's expert selection.
            old_action_log_probs = action_log_probs.detach()

        # Debug observability: MOLT_DUMP_ROLLOUT_LOGPROBS=<path> dumps per-position
        # token_id / rollout(vLLM) logprob / actor recomputed logprob for the first
        # sequence of the first microbatch (rank 0, once) — the token-level evidence
        # needed to diagnose rollout-vs-actor logprob misalignment (e.g. a one-token
        # shift shows up as actor_logp[i] ~ vllm_logp[i+1]).
        dump_path = os.environ.get("MOLT_DUMP_ROLLOUT_LOGPROBS")
        if dump_path and rollout_log_probs is not None and not getattr(self, "_rollout_logprob_dumped", False):
            self._rollout_logprob_dumped = True
            if torch.distributed.get_rank() == 0:
                with open(dump_path, "w") as f:
                    f.write("pos\ttoken_id\tvllm_logp\tactor_logp\tmask\n")
                    rows = zip(
                        sequences[0, 1:].tolist(),
                        rollout_log_probs[0].float().tolist(),
                        action_log_probs[0].detach().float().tolist(),
                        action_mask[0].long().tolist(),
                    )
                    for j, (t, v, a, m) in enumerate(rows):
                        f.write(f"{j}\t{t}\t{v:.6f}\t{a:.6f}\t{m}\n")
                logger.info(f"MOLT_DUMP_ROLLOUT_LOGPROBS: wrote token-level logprob dump to {dump_path}")

        # Stage 3: compute policy loss and metric-only policy diagnostics.
        # reported_actor_loss is a plain per-token mean for logging, decoupled
        # from the global token-mean used for the gradient (actor_loss).
        actor_loss, reported_actor_loss, clip_ratio, policy_kl, vllm_kl, is_filter_ratio = self.actor_loss_fn(
            action_log_probs,
            old_action_log_probs,
            advantages,
            action_mask=action_mask,
            rollout_log_probs=rollout_log_probs,
            dp_size=loss_data_parallel_size,
            batch_num_tokens=batch_num_tokens,
            global_batch_size=batch_num_seqs,
            prompt_token_counts=prompt_token_counts,
            top_log_probs=model_output.get("action_top_log_probs"),
            rollout_top_log_probs=rollout_top_log_probs,
        )
        experience.info["policy_clip_ratio"] = clip_ratio.detach()
        experience.info["policy_kl"] = policy_kl.detach()
        if vllm_kl is not None:
            experience.info["vllm_kl"] = vllm_kl.detach()
        if is_filter_ratio is not None:
            experience.info["is_filter_ratio"] = is_filter_ratio.detach()
        if rollout_log_probs is not None:
            experience.info.update(mismatch_metrics(rollout_log_probs, action_log_probs, action_mask))
        if rollout_top_log_probs is not None:
            # Score centering runs without the IS path, so report the train/rollout drift it would have
            # (k1 log-ratio mean) and how much of each distribution the top-k head covers: 1 - sampler
            # mass is the tail the correction has to model (the paper's k ablation).
            if vllm_kl is None:
                diff = rollout_log_probs.float() - action_log_probs.detach().float()
                experience.info["vllm_kl"] = masked_mean(
                    torch.nan_to_num(diff, nan=0.0, posinf=30.0, neginf=-30.0), action_mask
                )
            policy_head = model_output["action_top_log_probs"].detach()
            experience.info["sc_sampler_head_mass"] = masked_mean(
                rollout_top_log_probs.float().exp().sum(-1), action_mask
            )
            experience.info["sc_policy_head_mass"] = masked_mean(policy_head.float().exp().sum(-1), action_mask)

        # Stage 4: add optional KL-as-loss, MoE aux loss, and entropy regularization.
        if self.args.algo.kl.use_loss:
            if self.args.algo.kl.init_coef > 0:
                approx_kl = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    kl_estimator=self.args.algo.kl.estimator,
                    kl_ref=self.args.algo.kl.ref,
                )
                logprob_diff = torch.nan_to_num(
                    action_log_probs.float() - base_action_log_probs.float(),
                    nan=0.0,
                    posinf=30.0,
                    neginf=-30.0,
                )
            else:
                approx_kl = torch.zeros_like(action_log_probs)
                logprob_diff = torch.zeros_like(action_log_probs)
            kl_loss = agg_loss(
                approx_kl,
                action_mask,
                "token-mean",
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
            )
            mean_logprob_diff = masked_mean(logprob_diff, action_mask)
            # Report a plain per-token mean (kl_loss itself is global-token-mean
            # normalized for the gradient, i.e. a fraction-of-window, not a mean).
            experience.info["kl"] = masked_mean(approx_kl, action_mask).detach()
            experience.info["logprobs_diff"] = mean_logprob_diff.detach()
        else:
            kl_loss = 0

        total_loss = actor_loss + kl_loss * kl_ctl
        # MoE balancing loss. It is a per-microbatch mean, so divide by the
        # window's microbatch count to average it over the optimizer-step batch
        # (the token-level terms above are already whole-batch normalized).
        if self.aux_loss:
            aux_loss, _ = split_moe_aux_loss(model_output, self.aux_loss)
            total_loss += aux_loss * self.args.actor.aux_loss_coef / num_microbatches
        # entropy loss — only computed when entropy is actually wanted; matches
        # the return_entropy gating on the forward call above. With coef=0/None,
        # model_output.entropy was never materialized. entropy_loss is the plain
        # per-token mean reported in metrics; the gradient term uses the same
        # global token-mean as the policy loss.
        if bool(self.args.actor.entropy_coef):
            entropy = model_output.entropy[:, -experience.action_mask.shape[1] :]
            entropy_loss = masked_mean(entropy, action_mask)
            entropy_term = agg_loss(
                entropy,
                action_mask,
                "token-mean",
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
            )
            total_loss -= entropy_term * self.args.actor.entropy_coef
        else:
            entropy_loss = None

        # Stage 5: backward and optimizer step. The global token denominator
        # already normalizes over the whole optimizer-step batch, so the loss
        # must NOT be re-divided by the accumulation count (scale_loss_by_
        # accumulation=False) — same contract as the SFT trainer.
        if _prof:
            torch.cuda.synchronize()
            _pt = self.__dict__.setdefault("_phase_timers", {})
            _pt["fwd"] = _pt.get("fwd", 0.0) + (time.perf_counter() - _t_fwd0)
            _t_bwd0 = time.perf_counter()
        try:
            self.strategy.backward(
                total_loss,
                self.actor,
                self.actor_optim,
                name="actor",
                accumulate=not self.args.train.dynamic_batch_enable,
                scale_loss_by_accumulation=False,
                num_microbatches=num_microbatches,
                # Defer the grad reduce-scatter to the optimizer-step microbatch (default);
                # MOLT_DEFER_GRAD_SYNC=0 syncs every microbatch. See _defer_grad_sync.
                sync_gradients=(is_optimizer_step if self._defer_grad_sync else True),
            )
        finally:
            cp_context_stack.close()
        if _prof:
            torch.cuda.synchronize()
            _pt["bwd"] = _pt.get("bwd", 0.0) + (time.perf_counter() - _t_bwd0)
            _t_opt0 = time.perf_counter()

        # The window loop owns the optimizer-step boundary (is_optimizer_step) for
        # every batching mode — grad-accum, dynamic token-budget, and
        # force-on-policy alike. Accumulate until then; step on the final
        # microbatch, where .grad is the fully reduced batch gradient.
        if is_optimizer_step:
            self.strategy.optimizer_step(
                self.actor_optim, self.actor, self.actor_scheduler, name="actor", accumulate=False
            )
        if _prof:
            torch.cuda.synchronize()
            _pt["optim"] = _pt.get("optim", 0.0) + (time.perf_counter() - _t_opt0)

        # Stage 6: collect weighted metrics from this microbatch.
        metrics = {"policy_loss": reported_actor_loss.detach()}
        weights = {"policy_loss": "token"}
        if entropy_loss is not None:
            metrics["entropy_loss"] = entropy_loss.detach()
            weights["entropy_loss"] = "token"

        # Action-token-weighted mean of the policy advantages. The aggregate is
        # near zero when batch whitening is enabled; otherwise it is the raw
        # policy-signal mean.
        metrics["advantage_mean"] = masked_mean(advantages, action_mask).detach()
        weights["advantage_mean"] = "token"

        metrics["actor_lr"] = self.actor_scheduler.get_last_lr()[0]
        weights["actor_lr"] = None
        # grad_norm is meaningful only on the optimizer-step microbatch, where
        # .grad is the fully reduced batch gradient.
        if is_optimizer_step:
            # True clip-time norm of the accumulated gradient. Normalization now
            # comes from the global token denominator (whole optimizer-step
            # batch), not a /accum factor, so after accumulation .grad is already
            # the correctly normalized batch gradient. This matches the value
            # clipped against max_norm and the grad_norm convention on wandb.
            metrics["actor_grad_norm"] = self.strategy.get_grad_norm(self.actor)
            weights["actor_grad_norm"] = None

        for k, v in experience.info.items():
            if isinstance(v, torch.Tensor):
                metrics[k] = v
                weights[k] = "token" if v.dim() == 0 else "sample"
            elif isinstance(v, list):
                # Numeric on the samples that report the key (None elsewhere, see make_experience_batch):
                # the metric is the mean over those samples. Text stays out of the metrics.
                vals = [item for item in v if item is not None]
                if vals and all(isinstance(item, (int, float, bool, torch.Tensor)) for item in vals):
                    metrics[k] = torch.tensor(vals, dtype=torch.float)
                    weights[k] = "sample"

        for f in fields(Experience):
            if f.name in {"rewards", "scores"} or not Experience.is_episode_tensor_field(f.name):
                continue
            value = getattr(experience, f.name)
            if isinstance(value, torch.Tensor) and f.name not in metrics:
                metrics[f.name] = value
                weights[f.name] = "sample"

        return {
            "metrics": metrics,
            "weights": weights,
            "num_samples": float(experience.action_mask.shape[0]),
            "num_action_tokens": float(action_mask.sum().item()),
        }

    def broadcast_to_vllm(self):
        torch.cuda.empty_cache()
        # FSDP2/AutoModel: `actor.model` is the FSDP2-wrapped HF model directly
        # (no DS-engine `.module` indirection); params are DTensors when sharded.
        model = self.actor.model

        from torch.distributed.tensor import DTensor

        ep_size = getattr(self.strategy.args.fsdp, "ep_size", 1) or 1
        model_config = getattr(model, "config", None)

        # LoRA: vLLM serves full weights, so refit broadcasts the adapter merged
        # into its base weight (W + scale·B@A) and skips the adapter entries.
        sd = model.state_dict()
        lora_merge = _lora_merge_map(model, sd)

        # Pack many small per-tensor broadcasts into large batched broadcasts.
        # Inspired by vLLM's `vllm.distributed.weight_transfer.packed_tensor`
        # — same idea, simplified (no double-buffer streams) since FSDP
        # `gather_full_param` already serializes on the default stream so
        # overlap gain is small. Cuts a 30B+ MoE refit from thousands of
        # RPC+broadcast pairs to ~tens.
        #
        # Only trainer rank 0 holds `_model_update_group`; non-rank-0 ranks
        # still call `gather_full_param` (an FSDP collective) but drop the
        # gathered tensor immediately — no point staging the batch on every rank.
        is_rank0 = torch.distributed.get_rank() == 0
        # --train.check_weight_update_equal: rank 0 arms the check, evaluated after the last flush.
        check_weight_update = is_rank0 and getattr(self.strategy.args.train, "check_weight_update_equal", False)
        if check_weight_update:
            ray.get([engine.reset_weight_update_check.remote() for engine in self.vllm_engines])
        if is_rank0:
            # vLLM's post-load weight processing (MoE kernel layouts) is re-run per layer across the flushes.
            ray.get([engine.begin_weight_update.remote() for engine in self.vllm_engines])
        # 512 MiB flushes, matching slime's `--update-weight-buffer-size` default
        # (512 * 1024**2). vLLM runs at high gpu_memory_utilization (~0.9-0.95) with
        # little free VRAM, and the receiver allocates a contiguous
        # `torch.empty(sum(sizes))` per flush — the old 1 GiB batch OOMed the engine.
        packed_threshold_bytes = 512 * 1024**2  # 512 MiB (slime default)

        pending_metas: list[tuple[str, torch.dtype, tuple[int, ...]]] = []
        pending_tensors: list[torch.Tensor] = []
        pending_bytes = 0

        def _flush():
            nonlocal pending_bytes
            if not pending_metas:
                return
            refs = [engine.update_weights_packed.remote(pending_metas) for engine in self.vllm_engines]
            flat = torch.cat([t.view(torch.uint8).view(-1) for t in pending_tensors], dim=0)
            self._model_update_group.broadcast(flat, src=0, stream=torch.cuda.current_stream())
            ray.get(refs)
            del flat
            pending_metas.clear()
            pending_tensors.clear()
            pending_bytes = 0

        for name, tensor in sd.items():
            if lora_merge and (name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight")):
                continue  # adapters reach vLLM merged into their base weight
            # Refit EVERY state_dict entry (each converted to HF names below). vLLM's
            # load_weights matches by name and ignores what it doesn't have, so the
            # "which weights to accept" decision lives on the vLLM side. We deliberately
            # do NOT pre-filter by a named_parameters requires_grad map: its FQNs differ
            # from state_dict's (custom-AutoModel / FSDP naming), so that filter silently
            # skipped ~all trained weights and left vLLM stuck on the base checkpoint
            # (vllm_kl then grew with training as the actor drifted from the stale engine).
            # Skip TE `_extra_state` (fp8 amax bookkeeping — a uint8 tensor in recent
            # TE, a BytesIO in older) and any other non-tensor. It is never a real
            # weight and vLLM has no param for it; the HF adapter drops it via
            # `exclude_key_regex` anyway (NeMo-RL relies on that same regex). Skip it
            # here so a tensor-valued `_extra_state` can't trip the expert guard below.
            if not torch.is_tensor(tensor) or name.endswith("_extra_state"):
                continue

            # EP-sharded experts must be DTensors so `gather_full_param`'s
            # `full_tensor()` collects every expert across the EP mesh. The
            # default torch_mm experts (GroupedExperts + ExpertParallel) are
            # DTensors, so this holds; but the TE GroupedLinear layout
            # (BackendConfig experts="te") keeps only this rank's local experts
            # as plain tensors, which would silently broadcast just rank-0's
            # slice. The train and rollout engines must share this DTensor
            # invariant — enforce it loudly rather than let their policies diverge.
            if ep_size > 1 and "expert" in name and not isinstance(tensor, DTensor):
                raise RuntimeError(
                    f"Refit: expert weight {name!r} is not a DTensor under ep_size={ep_size}; "
                    "EP-sharded experts would not be gathered (only rank-0's experts reach "
                    "vLLM). Build the MoE with BackendConfig experts='torch_mm' (the default)."
                )

            # Collective; every rank participates.
            weight, _ = gather_full_param(tensor)
            merge = lora_merge.get(name)
            if merge is not None:
                # Collectives too: every rank gathers A and B in the same order, rank 0 merges.
                # The merged bf16 weight differs from the trainer's W·x + scale·B(A·x) by one rounding.
                a, _ = gather_full_param(sd[merge[0]])
                b, _ = gather_full_param(sd[merge[1]])
                if is_rank0:
                    weight = weight + merge[2] * (b.float() @ a.float()).to(weight.dtype)
                del a, b
            if not is_rank0:
                del weight
                continue
            adapter = getattr(model, "state_dict_adapter", None)
            if adapter is None:
                hf_pairs = [(name, weight)]
            elif getattr(adapter, "convert_single_tensor_to_hf", None) is not None:
                hf_pairs = adapter.convert_single_tensor_to_hf(
                    name, weight, exclude_key_regex=r".*_extra_state.*", quantization=False
                )
            elif getattr(adapter, "to_hf", None) is not None:
                hf_pairs = list(adapter.to_hf({name: weight}, exclude_key_regex=r".*_extra_state.*").items())
            else:
                raise RuntimeError(
                    f"{type(model).__name__} uses an AutoModel state_dict_adapter without "
                    "`convert_single_tensor_to_hf`; vLLM refit cannot safely map this custom "
                    "weight layout to HuggingFace/vLLM names."
                )
            for hf_name, hf_weight in hf_pairs:
                if not torch.is_tensor(hf_weight) or not hf_weight.is_floating_point():
                    continue
                if _skip_tied_lm_head(model_config, hf_name):
                    continue  # redundant: vLLM gets the shared weight via embed_tokens
                # Dtype-faithful refit: keep each param in its native/compute dtype
                # instead of force-casting everything to a single `param_dtype`. vLLM's
                # `load_weights` casts each tensor to *that param's own* target dtype via
                # `param.data.copy_()`, so an fp32-kept weight (e.g. a fp32 MoE
                # router/gate) round-trips as fp32 rather than being silently
                # bf16-downcast (which previously corrupted routing). For bf16-target
                # params the final vLLM value is identical to the old forced-bf16 path
                # (the cast just happens on the receiver); the only cost is ~2x transfer
                # bytes for fp32 masters — negligible next to the broadcast lock-wait.
                target_dtype = hf_weight.dtype
                if (
                    os.environ.get("MOLT_REFIT_BF16_BULK", "0") == "1"
                    and hf_weight.dtype == torch.float32
                    and hf_weight.ndim >= 2
                    and not any(
                        k in hf_name
                        for k in (".mlp.gate.", ".router.", "dt_bias", "A_log", "norm", "shared_expert_gate")
                    )
                    and not (os.environ.get("MOLT_FP32_LM_HEAD", "0") == "1" and "lm_head" in hf_name)
                ):
                    target_dtype = torch.bfloat16
                hf_weight = hf_weight.to(
                    device=torch.device("cuda", torch.cuda.current_device()),
                    dtype=target_dtype,
                    non_blocking=True,
                ).contiguous()
                nbytes = hf_weight.numel() * hf_weight.element_size()
                # slime's `_chunk_by_size`: flush the accumulated batch BEFORE adding a
                # weight that would take it to/over the buffer size, so each broadcast
                # buffer stays bounded (an oversized lone tensor forms its own batch). The
                # old post-append check let a big tensor land on an already-near-threshold
                # batch, ballooning the receiver's contiguous buffer and OOM-ing vLLM. The
                # trailing `_flush()` after the loop sends the final partial batch.
                if pending_bytes and pending_bytes + nbytes >= packed_threshold_bytes:
                    _flush()
                pending_metas.append((hf_name, hf_weight.dtype, tuple(hf_weight.shape)))
                pending_tensors.append(hf_weight)
                pending_bytes += nbytes
            del weight

        if is_rank0:
            _flush()
            # Before the coverage check: until here a tied lm_head still shows as its own (meta) parameter.
            ray.get([engine.end_weight_update.remote() for engine in self.vllm_engines])

        if check_weight_update:
            # Which of the engine's weights did this broadcast never land on? The engines are
            # replicas, so one answers for all.
            unaddressed = ray.get(self.vllm_engines[0].weight_update_missing.remote())
            if unaddressed is None:
                logger.warning(
                    "[check_weight_update] cannot verify: vLLM reports assigned weights under names "
                    "that do not match its own parameters"
                )
            elif unaddressed:
                # Anything listed here kept its old value and makes the rollout stale.
                logger.warning(
                    f"[check_weight_update] {len(unaddressed)} vLLM weights the broadcast never "
                    f"landed on: {unaddressed[:10]}"
                )
            else:
                logger.info("[check_weight_update] the broadcast landed on every vLLM weight")

        torch.cuda.empty_cache()
        torch_dist_barrier_and_cuda_sync()


@ray.remote(num_gpus=1)
class PolicyModelActor(BaseModelActor):
    def init_model_from_pretrained(self, strategy: FsdpStrategy, pretrain, max_steps=None, vllm_engines=None):
        args = strategy.args
        self.save_hf_ckpt = args.ckpt.save_hf
        self.vllm_engines = vllm_engines
        self.max_steps = max_steps

        # Only set NCCL_CUMEM_ENABLE=0 on vLLM < 0.16; on >= 0.16 it causes
        # ncclCommInitRank to fail ("unhandled cuda error") under NCCL 2.27+.
        if getattr(args.vllm, "sync_backend", "nccl") == "nccl":
            import vllm
            from packaging import version as pkg_version

            if pkg_version.parse(vllm.__version__) < pkg_version.parse("0.16"):
                os.environ["NCCL_CUMEM_ENABLE"] = "0"

        self._setup_distributed(strategy)

        # LoRA patches the actor only: reference workers load the plain checkpoint, which
        # equals the step-0 policy (lora_B starts at zero), so KL-to-init is unchanged.
        actor = Actor(
            pretrain,
            attn_implementation=strategy.args.fsdp.attn_implementation,
            param_dtype=strategy.args.fsdp.param_dtype,
            device_mesh=strategy.device_mesh,
            moe_mesh=strategy.moe_mesh,
            distributed_config=strategy.distributed_config,
            moe_config=strategy.moe_config,
            activation_checkpointing=args.actor.gradient_checkpoint,
            packing_samples=strategy.args.fsdp.packing_samples,
            temperature=strategy.args.rollout.temperature,
            freeze_visual_encoder=getattr(strategy.args.actor, "freeze_visual_encoder", False),
            freeze_moe_router=getattr(strategy.args.actor, "freeze_moe_router", False),
            moe_aux_loss_coef=args.actor.aux_loss_coef,
            routing_replay=getattr(args.train, "routing_replay", False),
            lora_dim=args.actor.lora_dim,
            lora_alpha=args.actor.lora_alpha,
            lora_target_modules=args.actor.lora_target_modules,
        )
        if actor.peft_config is not None:
            # Two target sets the vLLM refit cannot merge: training them would leave the
            # rollout policy behind the trainer, so refuse at build rather than diverge.
            if getattr(actor.model.config, "tie_word_embeddings", False):
                lm_head = getattr(actor.model, "lm_head", None)
                if lm_head is not None and getattr(lm_head, "lora_A", None) is not None:
                    # The refit skips a tied lm_head (vLLM takes it from embed_tokens).
                    raise ValueError(
                        "LoRA targets a tied lm_head, whose trained delta cannot reach vLLM "
                        "(the refit skips it in favour of embed_tokens). Exclude it, e.g. "
                        "--actor.lora_target_modules '*.q_proj' '*.k_proj' '*.v_proj' '*.o_proj'."
                    )
            for name, module in actor.model.named_modules():
                if getattr(module, "lora_gate_and_up_A", None) is not None:
                    # Grouped MoE adapters are not lora_A/lora_B, so the merge never sees them.
                    raise ValueError(
                        f"LoRA targets MoE experts ({name}), which the vLLM refit cannot merge. "
                        "Restrict --actor.lora_target_modules to linear layers (e.g. '*.q_proj' ...)."
                    )
        if vllm_engines is not None:
            adapter = getattr(actor.model, "state_dict_adapter", None)
            if (
                adapter is not None
                and getattr(adapter, "convert_single_tensor_to_hf", None) is None
                and getattr(adapter, "to_hf", None) is None
            ):
                raise RuntimeError(
                    f"{type(actor.model).__name__} uses an AutoModel state_dict_adapter without "
                    "`convert_single_tensor_to_hf`; vLLM refit cannot safely map this custom "
                    "weight layout to HuggingFace/vLLM names."
                )
        strategy.print(actor)

        # configure tokenizer
        self.tokenizer = get_tokenizer(
            pretrain, actor.model, "left", use_fast=not strategy.args.data.disable_fast_tokenizer
        )

        actor_cfg = {
            "optim": args.actor.optim,
            "muon": vars(args.actor.muon),
            "adam": vars(args.actor.adam),
            "lr_scheduler": args.actor.lr_scheduler,
            "lr_warmup_ratio": args.actor.lr_warmup_ratio,
            "min_lr_ratio": args.actor.min_lr_ratio,
            "max_norm": args.actor.max_norm,
            "scheduler_steps": max_steps,
        }
        self.actor, self.actor_optim, self.actor_scheduler = strategy.prepare((actor, actor_cfg))

        # load checkpoint
        self.checkpoint_states = {}
        ckpt_path = os.path.join(args.ckpt.path, "_actor")
        if args.ckpt.load_enable and os.path.exists(ckpt_path):
            strategy.print(f"Loading the checkpoint: {ckpt_path}")
            # LOAD_MODEL_ONLY=1: skip optim/scheduler state to allow switching optimizer kinds
            # (e.g. Adam ckpt → Muon resume). LambdaLR's strict-zip on get_lr breaks when
            # base_lrs (loaded, 1 entry for Adam) mismatches lr_lambdas (fresh, 4 entries for Muon).
            model_only = os.environ.get("LOAD_MODEL_ONLY", "0") == "1"
            _, states = strategy.load_ckpt(
                self.actor.model,
                ckpt_path,
                optimizer=None if model_only else self.actor_optim,
                scheduler=None if model_only else self.actor_scheduler,
            )
            self.checkpoint_states = states

        # configure Trainer
        self.trainer = PolicyTrainer(
            strategy,
            self.actor,
            actor_optim=self.actor_optim,
            actor_scheduler=self.actor_scheduler,
            micro_train_batch_size=args.train.micro_batch_size,
            tokenizer=self.tokenizer,
            vllm_engines=self.vllm_engines,
        )
        # Move long-lived model/FSDP/Triton objects out of cyclic GC generations so
        # subsequent gc.collect() calls stay sub-50ms instead of multi-second pauses.
        if os.environ.get("MOLT_PAUSE_GC_DURING_TRAIN", "1") == "1":
            gc.collect()
            gc.freeze()

    @staticmethod
    @contextmanager
    def _pause_gc_during_train():
        """Suspend cyclic Python GC and Ray's async PythonGCThread during lockstep
        multi-rank NCCL collectives, then run one synchronized gc.collect() afterward."""
        if os.environ.get("MOLT_PAUSE_GC_DURING_TRAIN", "1") != "1":
            yield
            return
        was_enabled = gc.isenabled()
        gc.disable()
        paused_threads = []
        for t in threading.enumerate():
            if t.name == "PythonGCThread" and hasattr(t, "_gc_collect_func"):
                paused_threads.append((t, t._gc_collect_func))
                t._gc_collect_func = lambda: 0
        try:
            yield
        finally:
            for t, orig_fn in paused_threads:
                t._gc_collect_func = orig_fn
            if was_enabled:
                gc.enable()
            gc.collect()

    def warmup_compile(self):
        """Run synthetic forward+backward passes (zero optimizer steps) while Batch 1 rolls out.

        Pre-compiles Triton/FLA GDN, FlashAttention, chunked LM head, fp32 residual, ViT, and
        FSDP2/CP NCCL rings before GL1 arrives while keeping trainer GPUs productively busy
        during cold-start rollout generation. Weights, optimizer states, LR scheduler, and RNG
        state are guaranteed bit-for-bit unchanged.
        """
        device = torch.device("cuda", torch.cuda.current_device())
        args = self.strategy.args
        cp_size = max(1, int(getattr(args.fsdp, "cp_size", 1) or 1))
        align = 16 * cp_size
        max_cap = int(getattr(args.train, "max_tokens_per_gpu", 65536) or 65536) * cp_size
        raw_lens = os.environ.get("MOLT_TRAINER_WARMUP_SEQLENS", "16384,65536,131072")
        seqlens = []
        for tok in raw_lens.split(","):
            tok = tok.strip()
            if not tok:
                continue
            val = min(int(tok), max_cap)
            val = max(align * 4, (val // align) * align)
            if val not in seqlens:
                seqlens.append(val)
        if not seqlens:
            return {"steps": 0, "seconds": 0.0}

        model_cfg = getattr(self.actor.model, "config", None)
        is_vlm = bool(getattr(self.actor, "is_vlm", False))
        top_k = int(getattr(args.algo.advantage, "score_centering_top_k", 0) or 0)
        image_token_id = getattr(model_cfg, "image_token_id", None)
        vision_start_id = getattr(model_cfg, "vision_start_token_id", None)
        vision_end_id = getattr(model_cfg, "vision_end_token_id", None)
        vision_cfg = getattr(model_cfg, "vision_config", None) if is_vlm else None
        n_imgs = (
            4
            if (is_vlm and image_token_id is not None and vision_start_id is not None and vision_cfg is not None)
            else 0
        )
        if n_imgs > 0:
            patch = int(getattr(vision_cfg, "patch_size", 16))
            t_patch = int(getattr(vision_cfg, "temporal_patch_size", 2))
            merge = int(getattr(vision_cfg, "spatial_merge_size", 2))
            in_ch = int(getattr(vision_cfg, "in_channels", 3))
            h_p = w_p = 256 // patch  # 16x16 patches for 256x256 LIBERO RGB frames
            toks_per_img = (h_p // merge) * (w_p // merge)  # 64 visual tokens/image
            pv_cols = in_ch * t_patch * patch * patch

        def _param_fingerprint() -> float:
            for p in self.actor.model.parameters():
                if p.is_floating_point() and p.numel() > 0:
                    local = p.to_local() if hasattr(p, "to_local") else p
                    if local.numel() > 0:
                        return float(local.detach().float().sum().item())
            return 0.0

        fp_before = _param_fingerprint()
        t_all = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        per_len = []

        with torch.random.fork_rng(devices=[device]), self._pause_gc_during_train():
            self.actor.train()
            for seqlen in seqlens:
                t0 = time.time()
                sequences = torch.randint(10, 1000, (1, seqlen), dtype=torch.long, device=device)
                attention_mask = torch.ones((1, seqlen), dtype=torch.long, device=device)
                act_len = min(2048, max(align, seqlen // 8))
                action_mask = torch.zeros((1, seqlen - 1), dtype=torch.bool, device=device)
                action_mask[:, -act_len:] = True
                top_ids = (
                    torch.randint(10, 1000, (1, seqlen - 1, top_k), dtype=torch.long, device=device)
                    if top_k > 1
                    else None
                )
                mm_inputs = {}
                span_per_img = toks_per_img + 2  # <vision_start> + image_tokens + <vision_end>
                if n_imgs > 0 and 16 + n_imgs * (span_per_img + 4) < seqlen - act_len - 16:
                    cursor = 16
                    for _ in range(n_imgs):
                        sequences[:, cursor] = int(vision_start_id)
                        sequences[:, cursor + 1 : cursor + 1 + toks_per_img] = int(image_token_id)
                        if vision_end_id is not None:
                            sequences[:, cursor + 1 + toks_per_img] = int(vision_end_id)
                        cursor += span_per_img + 4
                    mm_inputs["pixel_values"] = torch.zeros(
                        (n_imgs * h_p * w_p, pv_cols), dtype=torch.bfloat16, device=device
                    )
                    mm_inputs["image_grid_thw"] = torch.tensor(
                        [[1, h_p, w_p]] * n_imgs, dtype=torch.long, device=device
                    )

                cp_context_stack = ExitStack()
                try:
                    out = self.actor(
                        sequences,
                        action_mask,
                        attention_mask=attention_mask,
                        cp_context_stack=cp_context_stack,
                        return_entropy=bool(args.actor.entropy_coef),
                        top_ids=top_ids,
                        **mm_inputs,
                    )
                    loss = out["action_log_probs"].float().sum() * 1e-6
                    if "action_top_log_probs" in out:
                        loss = loss + out["action_top_log_probs"].float().sum() * 1e-6
                    self.strategy.backward(
                        loss,
                        self.actor,
                        self.actor_optim,
                        name="actor",
                        accumulate=False,
                        scale_loss_by_accumulation=False,
                        num_microbatches=1,
                        sync_gradients=True,
                    )
                finally:
                    cp_context_stack.close()
                self.actor.zero_grad(set_to_none=True)
                self.actor_optim.zero_grad(set_to_none=True)
                del out, loss, sequences, attention_mask, action_mask, top_ids, mm_inputs
                torch.cuda.synchronize()
                per_len.append((seqlen, round(time.time() - t0, 1)))

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        fp_after = _param_fingerprint()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        resv_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
        total_s = round(time.time() - t_all, 1)
        delta = abs(fp_after - fp_before)
        if torch.distributed.get_rank() == 0:
            print(
                f"[Warmup] Compiled {per_len} in {total_s}s | peak={peak_gb:.1f}/{resv_gb:.1f} GiB | param_delta={delta:.1e}",
                flush=True,
            )
        assert delta == 0.0, f"Warmup unexpectedly modified weights (delta={delta})"
        return {"seqlens": per_len, "seconds": total_s, "peak_gb": round(peak_gb, 1), "resv_gb": round(resv_gb, 1)}

    def fit(self, kl_ctl: float = 0, train: bool = True):
        """Train actor model with the replay buffer.

        ``train=False`` (critic warmup / actor freeze) skips the policy update but
        still drains the replay buffer, so it does not accumulate across the frozen
        steps while the critic keeps training on the same rollouts.
        """
        # MOLT_SKIP_EMPTY_CACHE=1 keeps the caching allocator's segments across steps (no first-touch
        # re-allocation stalls); only for trainer GPUs that share memory with nothing else.
        flush = os.environ.get("MOLT_SKIP_EMPTY_CACHE", "0") != "1"
        if flush:
            torch.cuda.empty_cache()
        status = {}
        with self._pause_gc_during_train():
            if train:
                self.actor.train()
                status = self.trainer.policy_train(kl_ctl)
            self.trainer.replay_buffer.clear()
        if flush:
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return status

    def export_hf_model(self):
        """Export HF safetensors snapshot to ckpt.output_dir.

        This is NOT a resumable checkpoint — for that, see ``save_checkpoint``
        (DCP rolling save). Called once at end of training to produce a
        deployable HF model directory.
        """
        args = self.strategy.args
        self.strategy.checkpoint.wait_async_hf_export()

        self.strategy.save_model(
            self.actor,
            self.tokenizer,
            args.ckpt.output_dir,
        )

    def forward(self, experience) -> torch.Tensor:
        """Old actor action log-probs for one rollout Experience — the old log-probs used off-policy
        and the student side of the KL-as-reward path (on_policy_distill / reinforce-KL). reload()
        first fetches the sample's heavy tensors (token ids / images / routing) from the producing
        runner's shared-memory store — they reach this rank straight from the runner, never through
        the controller. Called per sample by execute_batch; the controller attaches the result as
        action_log_probs."""
        experience = experience.reload()
        device = torch.cuda.current_device()

        # VLM: merge pre-processed multimodal inputs.
        mm_inputs = {}
        if experience.mm_train_inputs and getattr(self.actor, "is_vlm", False):
            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, device)

        routed_experts = experience.routed_experts
        self.actor.eval()
        with torch.no_grad():
            output = self.actor(
                experience.sequences.to(device),
                experience.action_mask.to(device),
                experience.attention_mask.to(device),
                # R3: replay rollout routing so old picks the same experts as training.
                routed_experts=routed_experts.to(device) if routed_experts is not None else None,
                **mm_inputs,
            )
        self.actor.train()  # reset model state
        return output["action_log_probs"].to("cpu")

    def broadcast_to_vllm(self):
        with self._pause_gc_during_train():
            self.trainer.broadcast_to_vllm()

    def get_checkpoint_states(self):
        return self.checkpoint_states

    def append(self, experience: Experience):
        # reload() fetches the sample's heavy tensors (images / token ids / routing) from the
        # producing runner's shared-memory store — they reach this rank straight from the runner,
        # never through the controller. A no-op for an already-local experience.
        self.trainer.replay_buffer.append(experience.reload())

    def apply_hot_reload(
        self,
        *,
        actor_lr: Optional[float] = None,
        is_correction_mode: Optional[str] = None,
        is_correction_threshold: Optional[list] = None,
    ) -> Dict:
        """Apply step-boundary hot-reload updates to this policy rank."""
        applied: Dict = {}
        if actor_lr is not None:
            effective_lr = self.trainer.set_actor_lr(actor_lr)
            applied["actor_lr"] = effective_lr
        if is_correction_mode is not None or is_correction_threshold is not None:
            mode, threshold = self.trainer.update_is_correction(
                is_correction_mode=is_correction_mode,
                is_correction_threshold=is_correction_threshold,
            )
            applied["is_correction_mode"] = mode
            applied["is_correction_threshold"] = list(threshold) if threshold is not None else None
        if applied and self.strategy.is_rank_0():
            logger.info(f"[HotReload][actor] applied on all ranks: {applied}")
        return applied

    def save_checkpoint(
        self,
        tag,
        client_states=None,
        metric_value=None,
        metric_key=None,
        force_hf_export: bool = False,
    ):
        args = self.strategy.args
        client_states = client_states or {}
        dcp_root = os.path.join(args.ckpt.path, "_actor")
        self.strategy.save_ckpt(
            self.actor.model,
            dcp_root,
            tag,
            args.ckpt.dcp_max_num,
            args.ckpt.max_mem,
            client_states,
            metric_value=metric_value,
            metric_key=metric_key,
            optimizer=self.actor_optim,
            scheduler=self.actor_scheduler,
        )
        if self.save_hf_ckpt or force_hf_export:
            save_hf_steps = max(1, int(getattr(args.ckpt, "save_hf_steps", 1) or 1))
            step_num = client_states.get("global_step")
            should_export_hf = (
                force_hf_export
                or tag.startswith("best")
                or step_num is None
                or (int(step_num) % save_hf_steps == 0)
            )
            if should_export_hf:
                # Versioned HF export mirrors the DCP layout (_actor/<tag>) and gets its own
                # recency pruning, so save_hf can run every step without unbounded disk growth.
                hf_root = os.path.join(args.ckpt.path, "_hf")
                peft_config = getattr(self.actor, "peft_config", None)
                if (getattr(args.ckpt, "async_save_hf", False) or force_hf_export) and peft_config is None:
                    self.strategy.checkpoint.start_async_hf_export_from_dcp(
                        self.actor,
                        self.tokenizer,
                        os.path.join(dcp_root, tag, "model"),
                        hf_root,
                        tag,
                        args.ckpt.max_num,
                        args.ckpt.max_mem,
                    )
                else:
                    self.strategy.save_model(self.actor, self.tokenizer, os.path.join(hf_root, tag))
                    self.strategy.prune_checkpoints(hf_root, tag, args.ckpt.max_num, args.ckpt.max_mem)
        torch_dist_barrier_and_cuda_sync()

    def wait_async_hf_export(self):
        self.strategy.checkpoint.wait_async_hf_export()
