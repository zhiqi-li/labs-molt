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

import asyncio
import json
import math
import os
import sys
import types
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

if "ray" not in sys.modules:
    fake_ray = types.ModuleType("ray")

    def remote(*args, **kwargs):
        if args and len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorator(obj):
            return obj

        return decorator

    fake_ray.remote = remote
    fake_ray.put = MagicMock()
    fake_ray.get = MagicMock(side_effect=lambda x: x)
    fake_ray.wait = MagicMock()
    fake_ray.cancel = MagicMock()
    fake_util = types.ModuleType("ray.util")
    fake_placement_group = types.ModuleType("ray.util.placement_group")
    fake_placement_group.PlacementGroup = type("PlacementGroup", (), {})
    fake_placement_group.placement_group = MagicMock()
    fake_util.placement_group = fake_placement_group
    fake_scheduling = types.ModuleType("ray.util.scheduling_strategies")
    fake_scheduling.PlacementGroupSchedulingStrategy = type("PlacementGroupSchedulingStrategy", (), {})
    fake_util.scheduling_strategies = fake_scheduling
    fake_util_queue = types.ModuleType("ray.util.queue")
    fake_util_queue.Empty = type("Empty", (Exception,), {})
    fake_util_queue.Full = type("Full", (Exception,), {})
    fake_util_queue.Queue = type("Queue", (), {})
    fake_ray.util = fake_util
    sys.modules["ray"] = fake_ray
    sys.modules["ray.util"] = fake_util
    sys.modules["ray.util.placement_group"] = fake_placement_group
    sys.modules["ray.util.scheduling_strategies"] = fake_scheduling
    sys.modules["ray.util.queue"] = fake_util_queue
if "vllm" not in sys.modules:
    fake_vllm = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_vllm.SamplingParams = SamplingParams
    sys.modules["vllm"] = fake_vllm

from molt.models.loss import PolicyLoss
from molt.trainer.hot_reload import (
    HotReloadContext,
    HotReloadController,
    apply_actor_lr_update,
)
from molt.trainer.rollout import samples_generator
from molt.trainer.rollout.samples_generator import SamplesGenerator


def _atomic_write_json(path: Path, payload) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_receipts(config_path: Path) -> list[dict]:
    receipt_path = Path(f"{config_path}.applied.jsonl")
    if not receipt_path.exists():
        return []
    return [json.loads(line) for line in receipt_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _default_ctx(**overrides) -> HotReloadContext:
    defaults = dict(
        rollout_batch_size=4,
        is_correction_level="token",
        is_correction_mode="mask",
        is_correction_gating="ratio",
        is_correction_threshold=[float("-inf"), float("inf")],
        partial_rollout_enable=True,
    )
    defaults.update(overrides)
    return HotReloadContext(**defaults)


def _unwrap_ray_class(cls):
    """Return the underlying Python class whether `ray` is real or stubbed."""
    meta = getattr(cls, "__ray_metadata__", None)
    if meta is not None and hasattr(meta, "modified_class"):
        return meta.modified_class
    return cls


# ---------------------------------------------------------------------------
# 1. Controller polling, dedup, malformed JSON resilience & audit receipts
# ---------------------------------------------------------------------------


def test_controller_disabled_when_path_is_none():
    ctrl = HotReloadController(None)
    assert not ctrl.enabled
    assert ctrl.poll(global_step=1, context=_default_ctx()) is None


def test_controller_missing_file_is_silent_noop(tmp_path):
    cfg = tmp_path / "hot_reload.json"
    ctrl = HotReloadController(str(cfg))
    assert ctrl.enabled
    assert ctrl.poll(global_step=1, context=_default_ctx()) is None
    assert _read_receipts(cfg) == []


def test_controller_mtime_and_sha256_dedup(tmp_path):
    cfg = tmp_path / "hot_reload.json"
    ctrl = HotReloadController(str(cfg))
    ctx = _default_ctx()

    _atomic_write_json(cfg, {"actor_lr": 3e-7})
    patch1 = ctrl.poll(global_step=1, context=ctx)
    assert patch1 is not None
    assert patch1.actor_lr == pytest.approx(3e-7)
    assert patch1.applied["actor_lr"] == pytest.approx(3e-7)

    # Identical stat -> fast O(1) stat no-op.
    assert ctrl.poll(global_step=2, context=ctx) is None

    # Rewrite identical bytes (new mtime_ns + new inode) -> sha256 dedup suppresses re-apply.
    _atomic_write_json(cfg, {"actor_lr": 3e-7})
    assert ctrl.poll(global_step=3, context=ctx) is None

    # Actually change content -> new patch emitted.
    _atomic_write_json(cfg, {"actor_lr": 2e-7})
    patch2 = ctrl.poll(global_step=4, context=ctx)
    assert patch2 is not None
    assert patch2.actor_lr == pytest.approx(2e-7)


def test_controller_malformed_json_and_non_dict_resilience(tmp_path, caplog):
    cfg = tmp_path / "hot_reload.json"
    ctrl = HotReloadController(str(cfg))
    ctx = _default_ctx()

    # Valid initial update.
    _atomic_write_json(cfg, {"actor_lr": 5e-7})
    first = ctrl.poll(global_step=1, context=ctx)
    assert first is not None and first.actor_lr == pytest.approx(5e-7)

    # Corrupt / half-written JSON -> loud warning, error receipt, NO exception!
    cfg.write_text('{"actor_lr": 3e-7, ', encoding="utf-8")
    with caplog.at_level("WARNING"):
        assert ctrl.poll(global_step=2, context=ctx) is None
    receipts = _read_receipts(cfg)
    assert len(receipts) == 1
    assert receipts[0]["step"] == 2
    assert "_error" in receipts[0]["rejected"]
    assert receipts[0]["applied"] == {}

    # Polling the same broken file again does not spam receipts.
    assert ctrl.poll(global_step=3, context=ctx) is None
    assert len(_read_receipts(cfg)) == 1

    # Non-dict JSON root (list) -> rejected without crashing.
    _atomic_write_json(cfg, ["actor_lr", 3e-7])
    assert ctrl.poll(global_step=4, context=ctx) is None
    receipts = _read_receipts(cfg)
    assert len(receipts) == 2
    assert "JSON object" in receipts[1]["rejected"]["_error"]

    # Fixing the file recovers cleanly!
    _atomic_write_json(cfg, {"actor_lr": 3e-7})
    recovered = ctrl.poll(global_step=5, context=ctx)
    assert recovered is not None
    assert recovered.actor_lr == pytest.approx(3e-7)


# ---------------------------------------------------------------------------
# 2. Strict allowlist, bounds validation & audit receipt formatting
# ---------------------------------------------------------------------------


def test_controller_strict_allowlist_and_bounds_rejection(tmp_path):
    cfg = tmp_path / "hot_reload.json"
    ctrl = HotReloadController(str(cfg))
    ctx = _default_ctx(rollout_batch_size=4)

    _atomic_write_json(
        cfg,
        {
            "unknown_key": 123,
            "actor_lr": -1e-6,
            "is_correction_mode": "invalid_mode",
            "vllm_generate_batch_size": 2,  # < rollout_batch_size (4)
            "save_steps": 0,
            "trigger_save_now": "yes",
            "stop_after_step": False,  # bool must not pass int check!
        },
    )
    patch = ctrl.poll(global_step=1, context=ctx)
    assert patch is not None
    assert patch.applied == {}
    for key in (
        "unknown_key",
        "actor_lr",
        "is_correction_mode",
        "vllm_generate_batch_size",
        "save_steps",
        "trigger_save_now",
        "stop_after_step",
    ):
        assert key in patch.rejected

    # Valid sibling keys still apply when an unknown/bad key is present.
    _atomic_write_json(
        cfg,
        {
            "actor_lr": 3e-7,
            "bogus_knob": True,
            "vllm_generate_batch_size": 6,
            "save_steps": 10,
            "stop_after_step": 4,
        },
    )
    patch2 = ctrl.poll(global_step=2, context=ctx)
    assert patch2 is not None
    assert patch2.actor_lr == pytest.approx(3e-7)
    assert patch2.vllm_generate_batch_size == 6
    assert patch2.save_steps == 10
    assert patch2.stop_after_step == 4
    assert "bogus_knob" in patch2.rejected
    assert set(patch2.applied.keys()) == {
        "actor_lr",
        "vllm_generate_batch_size",
        "save_steps",
        "stop_after_step",
    }

    # Boolean must be rejected for actor_lr, vllm_generate_batch_size, save_steps.
    _atomic_write_json(
        cfg,
        {
            "actor_lr": True,
            "vllm_generate_batch_size": True,
            "save_steps": True,
        },
    )
    patch3 = ctrl.poll(global_step=3, context=ctx)
    assert patch3 is not None
    assert patch3.actor_lr is None
    assert patch3.vllm_generate_batch_size is None
    assert patch3.save_steps is None
    assert set(patch3.rejected.keys()) == {"actor_lr", "vllm_generate_batch_size", "save_steps"}


def test_controller_is_correction_validation_and_receipt_inf_serialization(tmp_path):
    cfg = tmp_path / "hot_reload.json"
    ctrl = HotReloadController(str(cfg))

    # Atomic pair rejection: valid mode + invalid threshold -> NEITHER applied.
    _atomic_write_json(cfg, {"is_correction_mode": "trunc", "is_correction_threshold": -2.0})
    p_bad = ctrl.poll(global_step=1, context=_default_ctx())
    assert p_bad is not None
    assert p_bad.is_correction_mode is None
    assert p_bad.is_correction_threshold is None
    assert "is_correction_threshold" in p_bad.rejected

    # Incompatible level/mode: geo + trunc rejected by shared PolicyLoss validator.
    _atomic_write_json(cfg, {"is_correction_mode": "trunc", "is_correction_threshold": 2.0})
    p_geo = ctrl.poll(global_step=2, context=_default_ctx(is_correction_level="geo", is_correction_mode="mask"))
    assert p_geo is not None
    assert p_geo.is_correction_mode is None
    assert "is_correction_mode" in p_geo.rejected

    # Rejected when is_correction_level == "off".
    _atomic_write_json(cfg, {"is_correction_mode": "trunc", "is_correction_threshold": 2.5})
    p_off = ctrl.poll(global_step=3, context=_default_ctx(is_correction_level="off"))
    assert p_off is not None
    assert p_off.is_correction_mode is None
    assert "is_correction_mode" in p_off.rejected

    # Valid transition: scalar 2.0 -> [-inf, 2.0] and strict RFC 8259 receipt JSON (no bare -Infinity).
    _atomic_write_json(cfg, {"is_correction_mode": "trunc", "is_correction_threshold": 2.0})
    p_ok = ctrl.poll(global_step=4, context=_default_ctx())
    assert p_ok is not None
    assert p_ok.is_correction_mode == "trunc"
    assert p_ok.is_correction_threshold == [float("-inf"), 2.0]
    ctrl.write_receipt(step=4, sha256=p_ok.sha256, applied=p_ok.applied, rejected=p_ok.rejected)

    receipt_raw = Path(f"{cfg}.applied.jsonl").read_text(encoding="utf-8")
    assert "Infinity" not in receipt_raw  # strict JSON compliant!
    receipts = _read_receipts(cfg)
    assert len(receipts) == 1
    assert receipts[0]["step"] == 4
    assert receipts[0]["applied"]["is_correction_mode"] == "trunc"
    assert receipts[0]["applied"]["is_correction_threshold"] == ["-inf", 2.0]

    # String "inf" threshold works cleanly too.
    _atomic_write_json(cfg, {"is_correction_mode": "mask", "is_correction_threshold": "inf"})
    p_inf = ctrl.poll(global_step=5, context=_default_ctx())
    assert p_inf is not None
    assert p_inf.is_correction_threshold == [float("-inf"), float("inf")]


def test_controller_trigger_save_now_one_shot_dedup(tmp_path):
    cfg = tmp_path / "hot_reload.json"
    ctrl = HotReloadController(str(cfg))
    ctx = _default_ctx()

    # With explicit save_nonce: fires once even when another field changes under the same nonce.
    _atomic_write_json(cfg, {"actor_lr": 3e-7, "trigger_save_now": True, "save_nonce": "ckpt-1"})
    p1 = ctrl.poll(global_step=1, context=ctx)
    assert p1 is not None and p1.trigger_save_now is True

    _atomic_write_json(cfg, {"actor_lr": 2e-7, "trigger_save_now": True, "save_nonce": "ckpt-1"})
    p2 = ctrl.poll(global_step=2, context=ctx)
    assert p2 is not None
    assert p2.actor_lr == pytest.approx(2e-7)
    assert p2.trigger_save_now is False  # same save_nonce already consumed!

    # New save_nonce fires again.
    _atomic_write_json(cfg, {"actor_lr": 2e-7, "trigger_save_now": True, "save_nonce": "ckpt-2"})
    p3 = ctrl.poll(global_step=3, context=ctx)
    assert p3 is not None and p3.trigger_save_now is True

    # Without save_nonce: deduped by sha256; same sha256 -> no-op.
    _atomic_write_json(cfg, {"actor_lr": 1e-7, "trigger_save_now": True})
    p4 = ctrl.poll(global_step=4, context=ctx)
    assert p4 is not None and p4.trigger_save_now is True
    assert ctrl.poll(global_step=5, context=ctx) is None


def test_controller_stop_after_step_set_and_clear(tmp_path):
    cfg = tmp_path / "hot_reload.json"
    ctrl = HotReloadController(str(cfg))
    ctx = _default_ctx()

    _atomic_write_json(cfg, {"stop_after_step": 4})
    p1 = ctrl.poll(global_step=1, context=ctx)
    assert p1 is not None and p1.stop_after_step_set is True and p1.stop_after_step == 4

    _atomic_write_json(cfg, {"stop_after_step": None})
    p2 = ctrl.poll(global_step=2, context=ctx)
    assert p2 is not None and p2.stop_after_step_set is True and p2.stop_after_step is None


# ---------------------------------------------------------------------------
# 3. Optimizer + Scheduler LR update parity across steps
# ---------------------------------------------------------------------------


def test_apply_actor_lr_update_constant_scheduler_and_weight_step():
    w_decay = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    w_nodecay = torch.nn.Parameter(torch.tensor([3.0]))
    opt = torch.optim.SGD(
        [
            {"params": [w_decay], "weight_decay": 0.0},
            {"params": [w_nodecay], "weight_decay": 0.0},
        ],
        lr=1e-6,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: 1.0)

    # Step 1 at 1e-6.
    w_decay.grad = torch.ones_like(w_decay)
    w_nodecay.grad = torch.ones_like(w_nodecay)
    opt.step()
    sched.step()
    assert [g["lr"] for g in opt.param_groups] == [pytest.approx(1e-6), pytest.approx(1e-6)]

    # Hot-reload to 3e-7.
    active_lr = apply_actor_lr_update(opt, sched, 3e-7)
    assert active_lr == pytest.approx(3e-7)
    assert [g["lr"] for g in opt.param_groups] == [pytest.approx(3e-7), pytest.approx(3e-7)]
    assert sched.get_last_lr() == [pytest.approx(3e-7), pytest.approx(3e-7)]

    # Step 2 actually moves weights by 3e-7, and scheduler.step() preserves 3e-7!
    before = w_decay.detach().clone()
    w_decay.grad = torch.ones_like(w_decay)
    w_nodecay.grad = torch.ones_like(w_nodecay)
    opt.step()
    sched.step()
    torch.testing.assert_close(before - w_decay.detach(), torch.full_like(before, 3e-7))
    assert [g["lr"] for g in opt.param_groups] == [pytest.approx(3e-7), pytest.approx(3e-7)]
    assert sched.get_last_lr() == [pytest.approx(3e-7), pytest.approx(3e-7)]


def test_apply_actor_lr_update_cosine_lambda_scheduler_honors_curve():
    # Mirrors HuggingFace transformers.get_scheduler("cosine", ...), which returns LambdaLR.
    total_steps = 10
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([p], lr=1e-6)

    def cosine_lambda(current_step: int) -> float:
        progress = current_step / float(total_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=cosine_lambda)
    for _ in range(3):
        opt.step()
        sched.step()

    expected_factor_step3 = cosine_lambda(3)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-6 * expected_factor_step3)

    # Hot-reload base LR from 1e-6 -> 3e-7 mid-cosine schedule.
    active_lr = apply_actor_lr_update(opt, sched, 3e-7)
    assert sched.base_lrs == [pytest.approx(3e-7)]
    assert active_lr == pytest.approx(3e-7 * expected_factor_step3)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-7 * expected_factor_step3)

    # Next scheduler step continues smoothly on the 3e-7 cosine curve!
    opt.step()
    sched.step()
    expected_factor_step4 = cosine_lambda(4)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-7 * expected_factor_step4)
    assert sched.get_last_lr() == [pytest.approx(3e-7 * expected_factor_step4)]


def test_apply_actor_lr_update_pytorch_cosine_annealing_lr():
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=0.0)
    for _ in range(2):
        opt.step()
        sched.step()

    apply_actor_lr_update(opt, sched, 4e-7)
    assert sched.base_lrs == [pytest.approx(4e-7)]
    expected_step2 = 4e-7 * (1 + math.cos(math.pi * 2 / 10)) / 2
    assert opt.param_groups[0]["lr"] == pytest.approx(expected_step2)

    opt.step()
    sched.step()
    expected_step3 = 4e-7 * (1 + math.cos(math.pi * 3 / 10)) / 2
    assert opt.param_groups[0]["lr"] == pytest.approx(expected_step3)


# ---------------------------------------------------------------------------
# 4. PolicyLoss IS mode/threshold live update actually changes loss values
# ---------------------------------------------------------------------------


def test_policy_loss_update_is_correction_changes_loss_values():
    # Token 0 has importance weight exp(0 - (-ln(10))) = 10.0; Token 1 has weight 1.0.
    logp = torch.zeros(1, 2)
    old_logp = torch.zeros(1, 2)
    adv = torch.ones(1, 2)
    mask = torch.ones(1, 2, dtype=torch.bool)
    rollout_logp = torch.tensor([[-math.log(10.0), 0.0]])

    loss_fn = PolicyLoss(
        is_correction_level="token",
        is_correction_mode="mask",
        is_correction_threshold=[float("-inf"), float("inf")],
    )

    # Under mask [-inf, inf], neither token is masked: loss = -(10.0 + 1.0) / 2 = -5.5.
    loss_before, _, _, _, _, filter_before = loss_fn(
        logp, old_logp, adv, action_mask=mask, rollout_log_probs=rollout_logp
    )
    torch.testing.assert_close(loss_before, torch.tensor(-5.5))
    torch.testing.assert_close(filter_before, torch.tensor(0.0))

    # Hot-reload to trunc [-inf, 2.0]: weight 10.0 is truncated to 2.0 -> loss = -(2.0 + 1.0) / 2 = -1.5!
    mode, thresh = loss_fn.update_is_correction(is_correction_mode="trunc", is_correction_threshold=2.0)
    assert mode == "trunc"
    assert thresh == [float("-inf"), 2.0]

    loss_trunc, _, _, _, _, _ = loss_fn(logp, old_logp, adv, action_mask=mask, rollout_log_probs=rollout_logp)
    torch.testing.assert_close(loss_trunc, torch.tensor(-1.5))
    assert not torch.allclose(loss_before, loss_trunc)

    # Hot-reload to mask [0.5, 2.0]: weight 10.0 is masked out (0.0) -> loss = -(0.0 + 1.0) / 2 = -0.5, filter=0.5!
    loss_fn.update_is_correction(is_correction_mode="mask", is_correction_threshold=[0.5, 2.0])
    loss_mask, _, _, _, _, filter_mask = loss_fn(logp, old_logp, adv, action_mask=mask, rollout_log_probs=rollout_logp)
    torch.testing.assert_close(loss_mask, torch.tensor(-0.5))
    torch.testing.assert_close(filter_mask, torch.tensor(0.5))

    # Invalid hot-reload leaves prior state completely untouched (atomic!).
    with pytest.raises(ValueError):
        loss_fn.update_is_correction(is_correction_mode="clip", is_correction_threshold=[5.0, 2.0])
    assert loss_fn.is_correction_mode == "mask"
    assert loss_fn.is_correction_threshold == [0.5, 2.0]


# ---------------------------------------------------------------------------
# 5. SamplesGenerator live inflight resize + clean stop cancellation
# ---------------------------------------------------------------------------


def _make_fake_generator(batch_size=3, generate_batch_size=4, num_prompts=20, partial=True):
    generator = object.__new__(SamplesGenerator)
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(
            batch_size=batch_size,
            n_samples_per_prompt=1,
            vllm_generate_batch_size=generate_batch_size,
        ),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=partial),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(num_prompts)]
    generator._dispatch_to_agent_runners = lambda prompts, labels, images, **kw: [
        SimpleNamespace(group_id=prompt) for prompt in prompts
    ]
    return generator


def test_samples_generator_live_vllm_generate_batch_size_resize(monkeypatch):
    generator = _make_fake_generator(batch_size=3, generate_batch_size=4, num_prompts=20, partial=True)
    monkeypatch.setattr(
        samples_generator.ray,
        "wait",
        lambda handles, num_returns=1, **kwargs: ([handles[0]], list(handles[1:])),
    )
    monkeypatch.setattr(
        samples_generator.ray,
        "get",
        lambda handle: [(SimpleNamespace(group_ids=[handle.group_id]), None)],
    )

    # Cycle 1 at capacity 4: 4 dispatched + 2 refills = 6 total, 3 left in flight.
    s1, _, dispatched1, exhausted1 = generator.generate_samples()
    assert [s.group_ids[0] for s in s1] == ["p0", "p1", "p2"]
    assert dispatched1 == 6
    assert len(generator._inflight_rollouts) == 3
    assert not exhausted1

    # Hot-reload capacity 4 -> 6!
    old_bs = generator.set_vllm_generate_batch_size(6)
    assert old_bs == 4
    assert generator.args.rollout.vllm_generate_batch_size == 6

    # Cycle 2 at capacity 6: tops up 3 -> 6 (+3), then 2 refills (+2) = 5 dispatched, leaving 5 in flight!
    s2, _, dispatched2, exhausted2 = generator.generate_samples()
    assert [s.group_ids[0] for s in s2] == ["p3", "p4", "p5"]
    assert dispatched2 == 5
    assert len(generator._inflight_rollouts) == 5
    assert not exhausted2

    # Reject invalid sizes (< batch_size or bool).
    with pytest.raises(ValueError):
        generator.set_vllm_generate_batch_size(2)
    with pytest.raises(ValueError):
        generator.set_vllm_generate_batch_size(True)  # type: ignore[arg-type]


def test_samples_generator_should_stop_cancels_inflight(monkeypatch):
    generator = _make_fake_generator(batch_size=3, generate_batch_size=4, num_prompts=10, partial=True)
    cancelled = []
    monkeypatch.setattr(
        samples_generator.ray,
        "wait",
        lambda handles, num_returns=1, timeout=None: ([], list(handles)),
    )
    monkeypatch.setattr(
        samples_generator.ray,
        "cancel",
        lambda handle, **kwargs: cancelled.append((handle.group_id, kwargs)),
    )

    calls = {"n": 0}

    def should_stop():
        calls["n"] += 1
        return calls["n"] >= 2

    samples, _, _, exhausted = generator.generate_samples(should_stop=should_stop)
    assert samples == []
    assert exhausted is True
    assert [gid for gid, _ in cancelled] == ["p0", "p1", "p2", "p3"]
    assert generator._inflight_rollouts == []


# ---------------------------------------------------------------------------
# 6. End-to-end mocked TrainingActor + GeneratorControl 4-step hot-reload loop
# ---------------------------------------------------------------------------


class _LocalQueue:
    """In-memory stand-in for ray.util.queue.Queue."""

    def __init__(self):
        self._buf = deque()

    def put(self, item, block=True, timeout=None):
        self._buf.append(item)

    def put_nowait(self, item):
        self._buf.append(item)

    def get(self, block=True, timeout=None):
        return self._buf.popleft()

    def get_nowait(self):
        if not self._buf:
            raise sys.modules["ray.util.queue"].Empty()
        return self._buf.popleft()


class _FakeAsyncRemoteMethod:
    def __init__(self, coro_fn):
        self._coro_fn = coro_fn

    def remote(self, *args, **kwargs):
        return asyncio.run(self._coro_fn(*args, **kwargs))


class _FakeGeneratorControlHandle:
    """In-process wrapper matching GeneratorControl's async .method.remote(...) API."""

    def __init__(self, impl):
        self._impl = impl
        self.set_vllm_generate_batch_size = _FakeAsyncRemoteMethod(impl.set_vllm_generate_batch_size)
        self.get_vllm_generate_batch_size = _FakeAsyncRemoteMethod(impl.get_vllm_generate_batch_size)
        self.request_stop = _FakeAsyncRemoteMethod(impl.request_stop)
        self.is_stop_requested = _FakeAsyncRemoteMethod(impl.is_stop_requested)
        self.snapshot = _FakeAsyncRemoteMethod(impl.snapshot)


def test_training_actor_end_to_end_4step_hot_reload_and_stop(tmp_path, monkeypatch):
    from molt.trainer import rl_trainer

    monkeypatch.setattr(rl_trainer.ray, "get", lambda x: x)

    cfg_path = tmp_path / "hot_reload.json"

    # Simulated policy actor ranks (2 ranks) tracking live LR, IS config, and checkpoint saves.
    rank_states = [
        {"lr": 1e-6, "is_mode": "mask", "is_thresh": [float("-inf"), float("inf")]},
        {"lr": 1e-6, "is_mode": "mask", "is_thresh": [float("-inf"), float("inf")]},
    ]
    saved_ckpts: list[tuple[int, bool]] = []
    logged_steps: list[dict] = []

    class _FakeActorGroup:
        def async_run_method(self, method_name, **kwargs):
            if method_name == "apply_hot_reload":
                results = []
                for rank_state in rank_states:
                    res = {}
                    if kwargs.get("actor_lr") is not None:
                        rank_state["lr"] = kwargs["actor_lr"]
                        res["actor_lr"] = rank_state["lr"]
                    if (
                        kwargs.get("is_correction_mode") is not None
                        or kwargs.get("is_correction_threshold") is not None
                    ):
                        if kwargs.get("is_correction_mode") is not None:
                            rank_state["is_mode"] = kwargs["is_correction_mode"]
                        if kwargs.get("is_correction_threshold") is not None:
                            rank_state["is_thresh"] = kwargs["is_correction_threshold"]
                        res["is_correction_mode"] = rank_state["is_mode"]
                        res["is_correction_threshold"] = rank_state["is_thresh"]
                    results.append(res)
                return results
            if method_name == "save_checkpoint":
                tag = kwargs["tag"]
                step_num = int(tag.replace("global_step", ""))
                saved_ckpts.append((step_num, bool(kwargs.get("force_hf_export", False))))
                return [None, None]
            raise AssertionError(f"Unexpected actor method: {method_name}")

        def async_run_method_batch(self, method_name, **kwargs):
            return [None, None]

    # Build a minimal TrainingActor instance without launching Ray.
    actor = object.__new__(_unwrap_ray_class(rl_trainer.TrainingActor))
    actor.args = SimpleNamespace(
        algo=SimpleNamespace(
            advantage=SimpleNamespace(
                is_correction_level="token",
                is_correction_mode="mask",
                is_correction_gating="ratio",
                is_correction_threshold=[float("-inf"), float("inf")],
                score_centering_top_k=0,
            ),
            dynamic_filtering_enable=False,
        ),
        rollout=SimpleNamespace(batch_size=4, vllm_generate_batch_size=4),
        ckpt=SimpleNamespace(
            path=str(tmp_path / "ckpts"),
            save_steps=999,
            max_num=10,
            dcp_max_num=10,
            max_mem=1e9,
            eval_steps=-1,
            disable_eval_before_train=True,
            save_hf=True,
            async_save_hf=True,
        ),
        train=SimpleNamespace(
            hot_reload_config=str(cfg_path),
            force_sync_mode=True,
            partial_rollout_enable=True,
            routing_replay=False,
            total_steps=100,
        ),
        actor=SimpleNamespace(adam=SimpleNamespace(lr=1e-6)),
        logger=SimpleNamespace(logging_steps=1),
        vllm=SimpleNamespace(enable_sleep=False),
    )
    actor.actor_model_group = _FakeActorGroup()
    actor.critic_model_group = None
    actor.vllm_engines = []
    actor.rollout_queue = _LocalQueue()
    actor.rollout_slots = _LocalQueue()
    actor.vllm_lock = None
    actor.strategy = SimpleNamespace(args=actor.args, print=lambda *a, **k: None)
    actor.wandb_logger = None
    actor.tensorboard_logger = None
    actor.best_eval_metric_value = float("-inf")
    actor.best_eval_metric_key = ""
    actor._latest_eval_metric_value = None
    actor.kl_ctl = SimpleNamespace(value=0.0, update=lambda *a, **k: None)
    actor.hot_reload = HotReloadController(str(cfg_path))
    gen_ctrl_impl = _unwrap_ray_class(rl_trainer.GeneratorControl)()
    actor.generator_control = _FakeGeneratorControlHandle(gen_ctrl_impl)
    actor._stop_after_step = None
    actor._pending_save_now = False
    actor._last_saved_step = None
    actor._last_saved_hf_step = None
    actor._latest_client_states = {}

    # Seed 6 batches in the queue (hot-reload should stop cleanly at Step 4!).
    for step_idx in range(1, 7):
        actor.rollout_queue.put(
            (
                ["fake_exp"],
                {
                    "episode": 0,
                    "total_consumed_prompts": step_idx * 4,
                    "data_loader_state_dict": {"cursor": step_idx},
                },
                {},
                0.1,
                0.0,
            )
        )

    def _fake_train_step(experiences, global_step):
        next_step = global_step + 1
        # Record status right as the step finishes — mirrors real PolicyTrainer status['actor_lr'].
        status = {
            "actor_lr": rank_states[0]["lr"],
            "is_mode": rank_states[0]["is_mode"],
            "is_thresh": rank_states[0]["is_thresh"],
            "step": next_step,
        }
        logged_steps.append(status)
        # Simulate external operator / watcher writing hot_reload.json right after Step 1 finishes!
        if next_step == 1:
            _atomic_write_json(
                cfg_path,
                {
                    "actor_lr": 3e-7,
                    "is_correction_mode": "trunc",
                    "is_correction_threshold": 2.0,
                    "vllm_generate_batch_size": 6,
                    "trigger_save_now": True,
                    "save_nonce": "step1-ondemand",
                    "stop_after_step": 4,
                },
            )
        return status, next_step

    actor.train_step = _fake_train_step
    actor.broadcast_to_vllm = lambda: None

    actor.fit(global_step=0)

    # 1. Ran exactly 4 steps (stopped cleanly at stop_after_step=4, did NOT consume steps 5-6).
    assert [s["step"] for s in logged_steps] == [1, 2, 3, 4]

    # 2. Step 1 ran with initial config; Step 2 immediately reflected ALL hot-reloaded settings!
    assert logged_steps[0]["actor_lr"] == pytest.approx(1e-6)
    assert logged_steps[0]["is_mode"] == "mask"
    for s in logged_steps[1:]:
        assert s["actor_lr"] == pytest.approx(3e-7)
        assert s["is_mode"] == "trunc"
        assert s["is_thresh"] == [float("-inf"), 2.0]

    # 3. Both policy ranks received the exact broadcast!
    for rs in rank_states:
        assert rs["lr"] == pytest.approx(3e-7)
        assert rs["is_mode"] == "trunc"
        assert rs["is_thresh"] == [float("-inf"), 2.0]

    # 4. On-demand checkpoint saved at Step 1 with force_hf_export=True, AND final checkpoint saved at Step 4!
    assert (1, True) in saved_ckpts
    assert (4, True) in saved_ckpts

    # 5. GeneratorControl received both vllm_generate_batch_size=6 AND stop=True!
    assert asyncio.run(gen_ctrl_impl.snapshot()) == (6, True)

    # 6. Audit receipt file written with exact transition record.
    receipts = _read_receipts(cfg_path)
    assert len(receipts) == 1
    assert receipts[0]["step"] == 1
    assert receipts[0]["applied"]["actor_lr"] == pytest.approx(3e-7)
    assert receipts[0]["applied"]["is_correction_mode"] == "trunc"
    assert receipts[0]["applied"]["is_correction_threshold"] == ["-inf", 2.0]
    assert receipts[0]["applied"]["vllm_generate_batch_size"] == 6
    assert receipts[0]["applied"]["trigger_save_now"] is True
    assert receipts[0]["applied"]["stop_after_step"] == 4
    assert receipts[0]["rejected"] == {}


def test_generate_samples_actor_sync_generator_control(monkeypatch):
    from molt.trainer import rl_trainer

    monkeypatch.setattr(rl_trainer.ray, "get", lambda x: x)

    gen_ctrl_impl = _unwrap_ray_class(rl_trainer.GeneratorControl)()
    gen_actor = object.__new__(_unwrap_ray_class(rl_trainer.GenerateSamplesActor))
    gen_actor.generator_control = _FakeGeneratorControlHandle(gen_ctrl_impl)
    gen_actor.samples_generator = _make_fake_generator(batch_size=4, generate_batch_size=4, partial=False)
    gen_actor._partial_rollout = False
    gen_actor.args = gen_actor.samples_generator.args

    # Initially no stop, capacity stays 4.
    assert gen_actor._sync_generator_control() is False
    assert gen_actor.samples_generator.args.rollout.vllm_generate_batch_size == 4

    # Hot-reload capacity 4 -> 6 enables partial rollout and resizes SamplesGenerator.
    asyncio.run(gen_ctrl_impl.set_vllm_generate_batch_size(6))
    assert gen_actor._sync_generator_control() is False
    assert gen_actor.samples_generator.args.rollout.vllm_generate_batch_size == 6
    assert gen_actor._partial_rollout is True

    # Stop signal returns True cleanly.
    asyncio.run(gen_ctrl_impl.request_stop())
    assert gen_actor._sync_generator_control() is True


def test_policy_trainer_hot_reload_methods():
    from molt.trainer.workers.policy_actor import PolicyTrainer

    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda step: 1.0)
    loss_fn = PolicyLoss(
        is_correction_level="token",
        is_correction_mode="mask",
        is_correction_threshold=[float("-inf"), float("inf")],
    )

    trainer = object.__new__(PolicyTrainer)
    trainer.args = SimpleNamespace(
        actor=SimpleNamespace(adam=SimpleNamespace(lr=1e-6)),
        algo=SimpleNamespace(
            advantage=SimpleNamespace(
                is_correction_mode="mask",
                is_correction_threshold=[float("-inf"), float("inf")],
            )
        ),
    )
    trainer.actor_optim = opt
    trainer.actor_scheduler = sched
    trainer.actor_loss_fn = loss_fn

    active_lr = trainer.set_actor_lr(3e-7)
    assert active_lr == pytest.approx(3e-7)
    assert trainer.actor_optim.param_groups[0]["lr"] == pytest.approx(3e-7)
    assert trainer.actor_scheduler.get_last_lr() == [pytest.approx(3e-7)]
    assert trainer.args.actor.adam.lr == pytest.approx(3e-7)

    mode, thresh = trainer.update_is_correction(is_correction_mode="trunc", is_correction_threshold=2.0)
    assert mode == "trunc"
    assert thresh == [float("-inf"), 2.0]
    assert trainer.actor_loss_fn.is_correction_mode == "trunc"
    assert trainer.actor_loss_fn.is_correction_threshold == [float("-inf"), 2.0]
    assert trainer.args.algo.advantage.is_correction_mode == "trunc"
    assert trainer.args.algo.advantage.is_correction_threshold == [float("-inf"), 2.0]
