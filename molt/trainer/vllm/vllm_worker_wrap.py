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


class WorkerWrap:
    def init_worker_extension(self):
        """Optional vLLM worker-side precision hooks run before model construction."""
        import os

        if os.environ.get("MOLT_VLLM_FP32_GDN_GATES", "0") == "1":
            _keep_gdn_gates_fp32()

    def init_process_group(self, master_address, master_port, rank_offset, world_size, group_name, backend="nccl"):
        """Init torch process group for model weights update"""
        import torch

        from molt.utils.distributed_util import stateless_init_process_group

        assert torch.distributed.is_initialized(), "default torch process group must be initialized"
        assert group_name != "", "group name must not be empty"

        # One rank per vLLM worker GPU. The mp executor places an engine's whole
        # TP*DP worker set in a single torch world (get_rank() is global across the
        # data-parallel replicas), so the plain offset already gives every worker a
        # unique weight-sync rank.
        rank = torch.distributed.get_rank() + rank_offset
        self._model_update_group = stateless_init_process_group(
            master_address,
            master_port,
            rank,
            world_size,
            self.device,
        )
        print(
            f"init_process_group: master_address={master_address}, master_port={master_port}, ",
            f"rank={rank}, world_size={world_size}, group_name={group_name}",
        )

    def update_weights_packed(self, metas):
        """Receive ONE packed broadcast carrying many weights.

        ``metas`` is a list of ``(name, dtype, shape)``. Producer (rank 0 in
        the trainer) cats all tensors into a single uint8 buffer in the same
        order; here we split + reinterpret-cast back. Replaces thousands of
        per-tensor RPC+broadcast pairs with tens of ~512 MiB ones.

        Dtype-faithful: each meta carries the sender's own per-param dtype, which
        may differ from ``model_config.dtype`` (e.g. an fp32-kept MoE router/gate).
        We reconstruct each tensor at its *sent* dtype
        (per-meta ``dtype.itemsize`` / ``view(dtype)``) and hand it to vLLM's
        ``load_weights``, which casts to that param's target dtype via
        ``param.data.copy_()``. We must therefore NOT assert a single uniform dtype
        here — the old assert forced every weight through bf16 and silently
        downcast fp32-kept params, corrupting routing.
        """
        import math

        import torch
        from vllm.config import set_current_vllm_config

        sizes = [math.prod(shape) * dtype.itemsize for _, dtype, shape in metas]

        buf = torch.empty(sum(sizes), dtype=torch.uint8, device="cuda")
        self._model_update_group.broadcast(buf, src=0, stream=torch.cuda.current_stream())

        weights = [
            (name, part.view(dtype).view(*shape)) for (name, dtype, shape), part in zip(metas, buf.split(sizes))
        ]
        # A layer whose last weight lands in this flush is processed right here (begin_weight_update).
        with set_current_vllm_config(self.vllm_config):
            loaded = self.model_runner.model.load_weights(weights=weights)
        # Collect the names vLLM says it assigned, for the exact by-name coverage check
        # (--train.check_weight_update_equal). Only armed between reset/report calls.
        if getattr(self, "_weight_update_loaded", None) is not None and loaded:
            self._weight_update_loaded.update(loaded)
        # Warn on EVERY refit flush that vLLM ignored entirely (loaded nothing) -- a real
        # name-format break silently drops those updates -> stale rollout weights.
        # `load_weights` returns the set of *vLLM-internal* param names it assigned, which
        # differ from the HF names we send (vLLM's WeightsMapper strips the outer `model.`
        # prefix and fuses qkv/gate_up), so a per-name diff against our sent names would
        # false-positive on every remapped/fused weight. Keying off "loaded 0 of N" avoids
        # that: a healthy flush maps to >0 params; only a genuine mismatch maps to none.
        # No other refit logging.
        if loaded is not None and len(loaded) == 0 and weights:
            print(
                f"[refit] WARNING: vLLM loaded 0 of {len(weights)} refit weights in a flush "
                f"(names unrecognized -> dropped, rollout stays stale); sample sent: "
                f"{[name for name, _ in weights][:10]}",
                flush=True,
            )
        del buf

    def begin_weight_update(self):
        """Defer vLLM's post-load weight processing to the end of this refit.

        FlashInfer MoE kernels rewrite the expert weights after loading (TRT-LLM block layout,
        CUTLASS swapped gate/up halves; vllm-project/vllm#54699), so plain ``load_weights`` flushes
        alone leave checkpoint-layout bytes under the kernel. vLLM's layerwise reload re-runs the
        processing per completed layer, in place.
        """
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.reload import initialize_layerwise_reload

        with set_current_vllm_config(self.vllm_config):
            initialize_layerwise_reload(self.model_runner.model)
        import os

        if os.environ.get("MOLT_VLLM_FP32_GDN_GATES", "0") == "1":
            _cast_gdn_gates_fp32(self.model_runner.model, quiet=True)

    def end_weight_update(self):
        """Process the layers the broadcast left incomplete; restore the ones it never touched."""
        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.reload import finalize_layerwise_reload

        with set_current_vllm_config(self.vllm_config):
            finalize_layerwise_reload(self.model_runner.model, self.model_config)
        import os

        if os.environ.get("MOLT_VLLM_FP32_GDN_GATES", "0") == "1":
            _cast_gdn_gates_fp32(self.model_runner.model, quiet=True)

    def reset_weight_update_check(self):
        """Start collecting the param names ``load_weights`` assigns in the coming broadcast."""
        self._weight_update_loaded = set()

    def weight_update_missing(self):
        """This worker's float params that the broadcast never assigned, by exact name.

        ``None`` when the names are not comparable — either the model reports nothing, or it
        reports names from a different namespace than ``named_parameters()`` (vLLM models are
        free to return the pre-mapping or the fused name). The subset test is what makes this
        safe: without it, a namespace mismatch reads as "the whole model is stale", which is
        how a by-name check false-alarms.

        A weight the refit skips on purpose is listed too — a tied ``lm_head`` is never sent
        because it reaches vLLM through ``embed_tokens`` — so read the names, not the count.
        """
        loaded, self._weight_update_loaded = getattr(self, "_weight_update_loaded", None), None
        if not loaded:
            return None
        held = {name for name, param in self.model_runner.model.named_parameters() if param.is_floating_point()}
        if not (loaded <= held):
            return None
        derived_scales = _online_derived_scale_params(held, loaded)
        return sorted(held - (loaded | derived_scales))


def _online_derived_scale_params(held: set[str], loaded: set[str]) -> set[str]:
    """Return online-quantized MoE or dense-linear scale params whose parent BF16 weight was loaded.

    With online FP8 quantization (routed experts or dense linear), the trainer broadcasts BF16
    weights and vLLM's ``process_weights_after_loading`` recomputes ``*weight_scale[_inv]`` in
    place. Those derived scale tensors are refreshed iff their parent weight was assigned.
    """
    derived = set()
    for name in held:
        for suffix in (
            ".w13_weight_scale_inv",
            ".w2_weight_scale_inv",
            ".w13_weight_scale",
            ".w2_weight_scale",
            ".weight_scale_inv",
            ".weight_scale",
        ):
            if name.endswith(suffix):
                parent = name[: -len("_scale_inv")] if suffix.endswith("_scale_inv") else name[: -len("_scale")]
                if parent in loaded:
                    derived.add(name)
                break
    return derived


def _cast_gdn_gates_fp32(model, *, quiet: bool = False) -> int:
    import torch

    n_layers = 0
    for module in model.modules():
        if isinstance(getattr(module, "A_log", None), torch.nn.Parameter) and isinstance(
            getattr(module, "dt_bias", None), torch.nn.Parameter
        ):
            if module.dt_bias.data.dtype != torch.float32:
                module.dt_bias.data = module.dt_bias.data.float()
            n_layers += 1
    if n_layers and not quiet:
        print(f"[vLLM] Kept dt_bias in fp32 across {n_layers} Gated DeltaNet layers", flush=True)
    return n_layers


def _keep_gdn_gates_fp32():
    """Keep Gated DeltaNet ``dt_bias`` parameters in fp32 before checkpoint/refit weight load.

    vLLM 0.34 builds GDN ``A_log`` in fp32 but ``dt_bias`` in the model dtype (bf16),
    rounding fp32 checkpoint/refit ``dt_bias`` on load while the trainer computes the
    decay gate in fp32. Casting ``dt_bias`` in place before weight load preserves exact
    fp32 gate alignment with zero VRAM/throughput overhead.
    """
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    orig_create = BaseModelLoader.create_model
    if getattr(orig_create, "_molt_fp32_gdn_gates", False):
        return

    def create_model(self, *args, **kwargs):
        model = orig_create(self, *args, **kwargs)
        _cast_gdn_gates_fp32(model)
        return model

    create_model._molt_fp32_gdn_gates = True
    BaseModelLoader.create_model = create_model
