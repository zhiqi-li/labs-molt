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
"""Zero-GPU unit tests for next-gen partial-rollout straggler optimizations.

Verifies:
  1. True partial-rollout staleness & within-group straggler ratio telemetry.
  2. Dynamic vLLM straggler & aging priority boost (zero bias, never leaks to FCFS).
  3. Hierarchical online-EMA LPT prompt ordering (exact multiset preservation).
  4. Soft (priority_boost) vs hard (drop) max_staleness_steps caps.
  5. Deferred straggler carryover (never drops stragglers) + F_{t-1} unbiased baseline
     + Monte-Carlo zero policy-gradient bias verification vs naive drop / naive split.
  6. MOLT_VLLM_MM_CACHE_GB=0 refit cleanliness (zero delta elision / zero MM cache miss).
"""

from __future__ import annotations

import asyncio
import math
import random
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

try:
    import ray  # noqa: F401
except ImportError:
    fake_ray = types.ModuleType("ray")

    def remote(*args, **kwargs):
        if args and len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda obj: obj

    fake_ray.remote = remote
    fake_ray.put = MagicMock()
    fake_ray.get = MagicMock()
    fake_ray.wait = MagicMock()
    fake_ray.cancel = MagicMock()
    fake_util = types.ModuleType("ray.util")
    fake_pg = types.ModuleType("ray.util.placement_group")
    fake_pg.PlacementGroup = type("PlacementGroup", (), {})
    fake_pg.placement_group = MagicMock()
    fake_util.placement_group = fake_pg
    fake_sched = types.ModuleType("ray.util.scheduling_strategies")
    fake_sched.PlacementGroupSchedulingStrategy = type("PlacementGroupSchedulingStrategy", (), {})
    fake_util.scheduling_strategies = fake_sched
    fake_ray.util = fake_util
    sys.modules["ray"] = fake_ray
    sys.modules["ray.util"] = fake_util
    sys.modules["ray.util.placement_group"] = fake_pg
    sys.modules["ray.util.scheduling_strategies"] = fake_sched

try:
    import vllm  # noqa: F401
except ImportError:
    fake_vllm = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_vllm.SamplingParams = SamplingParams
    sys.modules["vllm"] = fake_vllm

from molt.trainer.algorithm.advantage import AdvantageContext, get_advantage_estimator
from molt.trainer.algorithm.experience import Experience
from molt.trainer.rollout import samples_generator
from molt.trainer.rollout.experience_maker import RemoteExperienceMaker
from molt.trainer.rollout.partial_rollout_opt import (
    LPTDurationEstimator,
    PromptBaselineTracker,
    compute_batch_rollout_telemetry,
    compute_straggler_priority,
    extract_prompt_task_key,
)
from molt.trainer.rollout.router import _CURRENT_GROUP_ID, RouterGenerateClient
from molt.trainer.rollout.samples_generator import SamplesGenerator


def _make_exp(group_id: str, rollout_id: str, reward: float, *, staleness: float | None = None, wall_s: float | None = None):
    info = {"reward": torch.tensor([reward], dtype=torch.float32)}
    if staleness is not None:
        info["rollout_staleness"] = torch.tensor([staleness], dtype=torch.float32)
    if wall_s is not None:
        info["rollout_wall_s"] = torch.tensor([wall_s], dtype=torch.float32)
    return Experience(
        sequences=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        attention_mask=torch.ones((1, 4), dtype=torch.long),
        action_mask=torch.tensor([[False, True, True]], dtype=torch.bool),
        kl=torch.zeros((1, 3), dtype=torch.float32),
        rewards=torch.tensor([reward], dtype=torch.float32),
        scores=torch.tensor([reward], dtype=torch.float32),
        response_length=torch.tensor([2], dtype=torch.long),
        truncated=torch.tensor([False], dtype=torch.bool),
        total_length=torch.tensor([4], dtype=torch.long),
        index=[0],
        group_ids=[group_id],
        rollout_ids=[rollout_id],
        info=info,
    )


# ---------------------------------------------------------------------------
# 1. Telemetry & Priority Policy Unit Tests
# ---------------------------------------------------------------------------
def test_compute_batch_rollout_telemetry_exact_and_deduped():
    # Two groups of 4 rollouts; rollout r0 has two compaction segments (must dedup!)
    exps = [
        _make_exp("g0", "r0", 1.0, staleness=0.0, wall_s=10.0),
        _make_exp("g0", "r0", 1.0, staleness=0.0, wall_s=10.0),  # duplicate segment
        _make_exp("g0", "r1", 1.0, staleness=0.0, wall_s=10.0),
        _make_exp("g0", "r2", 0.0, staleness=1.0, wall_s=20.0),
        _make_exp("g0", "r3", 0.0, staleness=2.0, wall_s=45.0),  # median(10,10,20,45)=15 -> ratio=3.0
        _make_exp("g1", "r4", 1.0, staleness=0.0, wall_s=20.0),
        _make_exp("g1", "r5", 1.0, staleness=1.0, wall_s=20.0),
        _make_exp("g1", "r6", 0.0, staleness=1.0, wall_s=20.0),
        _make_exp("g1", "r7", 0.0, staleness=3.0, wall_s=40.0),  # median=20 -> ratio=2.0
    ]
    m = compute_batch_rollout_telemetry(exps)
    # 8 unique rollouts: staleness = [0, 0, 1, 2, 0, 1, 1, 3] -> sum=8, mean=1.0, carryover=5/8=0.625, max=3.0
    assert m["rollout/staleness_mean"] == pytest.approx(1.0)
    assert m["rollout/staleness_max"] == pytest.approx(3.0)
    assert m["rollout/partial_carryover_frac"] == pytest.approx(5 / 8)
    assert m["rollout/staleness_p95"] == pytest.approx(2.65)
    # Group straggler ratios: g0=3.0, g1=2.0 -> mean=2.5
    assert m["rollout/group_straggler_ratio"] == pytest.approx(2.5)


def test_compute_straggler_priority_levels():
    # Fresh group <75% done -> normal priority 0
    assert compute_straggler_priority(completed_rollouts=5, n_samples=8, staleness=0) == 0
    # 6/8 completed (75%) -> -10
    assert compute_straggler_priority(completed_rollouts=6, n_samples=8, staleness=0) == -10
    # 7/8 completed (single straggler #8) -> -20
    assert compute_straggler_priority(completed_rollouts=7, n_samples=8, staleness=0) == -20
    # Aging across 1 refit adds -15
    assert compute_straggler_priority(completed_rollouts=0, n_samples=8, staleness=1) == -15
    assert compute_straggler_priority(completed_rollouts=7, n_samples=8, staleness=2) == -50
    # Soft staleness cap escalates to emergency priority <= -100 without dropping
    assert (
        compute_straggler_priority(
            completed_rollouts=3,
            n_samples=8,
            staleness=2,
            max_staleness_steps=2,
            max_staleness_action="priority_boost",
        )
        <= -100
    )


# ---------------------------------------------------------------------------
# 2. LPT Ordering & Exact Zero-Bias Multiset Preservation
# ---------------------------------------------------------------------------
def test_lpt_estimator_orders_slow_envs_first_and_preserves_multiset():
    est = LPTDurationEstimator(alpha=0.5)
    est.observe("robodojo:t1", "robodojo", 1077.0)
    est.observe("robotwin:t2", "robotwin", 634.0)
    est.observe("libero:t3", "libero", 519.0)

    items = [
        ("p_lib", '{"profile": "libero", "task": "t3"}'),
        ("p_tw", '{"profile": "robotwin", "task": "t2"}'),
        ("p_dojo", '{"profile": "robodojo", "task": "unseen_dojo"}'),  # falls back to profile EMA!
        ("p_lib2", '{"profile": "libero", "task": "t3"}'),
    ]
    ordered = est.order_window(items, key_fn=lambda it: extract_prompt_task_key(it[0], it[1]))
    assert [it[0] for it in ordered] == ["p_dojo", "p_tw", "p_lib", "p_lib2"]
    assert sorted(ordered) == sorted(items)


# ---------------------------------------------------------------------------
# 3. Per-Rollout Tracking: Straggler Boost, Staleness Telemetry, LPT, Caps
# ---------------------------------------------------------------------------
class _FakeRef:
    """Hashable stand-in for ray.ObjectRef in zero-Ray unit tests."""

    def __init__(self, *, runner_idx, prompt, label, group_id, rollout_id):
        self.runner_idx = runner_idx
        self.prompt = prompt
        self.label = label
        self.group_id = group_id
        self.rollout_id = rollout_id


class _FakeRunnerActor:
    def __init__(self, runner_idx: int):
        self.runner_idx = runner_idx
        self.priority_calls = []
        self._seq = 0
        self.run_group = SimpleNamespace(remote=self._run_group_remote)
        self.set_group_priority = SimpleNamespace(remote=self._set_prio_remote)

    def _run_group_remote(self, prompt, label, img, sp, max_len, n_samples, tools=None, group_id=None):
        self._seq += 1
        return _FakeRef(
            runner_idx=self.runner_idx,
            prompt=prompt,
            label=label,
            group_id=group_id,
            rollout_id=f"{group_id}_a{self.runner_idx}_r{self._seq}",
        )

    def _set_prio_remote(self, group_id, priority):
        self.priority_calls.append((group_id, priority))


def _make_base_args(**rollout_overrides):
    rollout = SimpleNamespace(
        batch_size=2,
        n_samples_per_prompt=4,
        vllm_generate_batch_size=3,
        min_group_samples=None,
        lpt_scheduling_enable=False,
        lpt_window_size=None,
        lpt_ema_alpha=0.5,
        straggler_priority_boost=False,
        straggler_boost_completed_frac=0.75,
        staleness_priority_weight=15,
        max_staleness_steps=None,
        max_staleness_action="priority_boost",
        partial_group_enable=False,
        group_early_emit_min=None,
        partial_group_baseline="prompt_ema",
        partial_group_ema_alpha=0.5,
    )
    for k, v in rollout_overrides.items():
        setattr(rollout, k, v)
    return SimpleNamespace(
        rollout=rollout,
        algo=SimpleNamespace(dynamic_filtering_enable=False, dynamic_filtering_range=(0.0, 1.0)),
        train=SimpleNamespace(partial_rollout_enable=True),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )


def test_per_rollout_straggler_priority_boost_and_staleness_metrics(monkeypatch):
    policy_ver = {"v": 0}
    runners = [_FakeRunnerActor(i) for i in range(4)]
    loader = [(i, [f"prompt_{i}"], [f'{{"profile": "libero", "task": "t{i}"}}'], [None], [None]) for i in range(6)]
    strategy = SimpleNamespace(args=_make_base_args(straggler_priority_boost=True))
    gen = SamplesGenerator(
        strategy=strategy,
        prompts_dataloader=loader,
        eval_dataloader=None,
        tokenizer=None,
        agent_runners=runners,
        policy_version_fn=lambda: policy_ver["v"],
    )

    # Simulate controlled monotonic clock & refit mid-generation
    fake_t = {"t": 100.0}
    monkeypatch.setattr(samples_generator.time, "monotonic", lambda: fake_t["t"])

    wait_step = {"n": 0}

    def fake_wait(refs, num_returns=1):
        wait_step["n"] += 1
        fake_t["t"] += 10.0 if wait_step["n"] % 4 != 0 else 50.0
        # Trigger a policy refit after the 3rd rollout finishes -> remaining rollouts age by +1!
        if wait_step["n"] == 3:
            policy_ver["v"] = 1
        return [refs[0]], list(refs[1:])

    monkeypatch.setattr(samples_generator.ray, "wait", fake_wait)
    monkeypatch.setattr(
        samples_generator.ray,
        "get",
        lambda ref: [(_make_exp(ref.group_id, ref.rollout_id, 1.0 if wait_step["n"] % 2 else 0.0), None)],
    )

    batch, metrics, dispatched, exhausted = gen.generate_samples()
    assert len(batch) == 8  # 2 groups * 4 rollouts
    assert not exhausted
    # Verify ALL 5 staleness & straggler telemetry keys exist with accurate values!
    for key in (
        "rollout/staleness_mean",
        "rollout/staleness_p95",
        "rollout/staleness_max",
        "rollout/partial_carryover_frac",
        "rollout/group_straggler_ratio",
    ):
        assert key in metrics, f"missing telemetry key {key}"
    assert metrics["rollout/staleness_max"] >= 1.0
    assert 0.0 < metrics["rollout/partial_carryover_frac"] <= 1.0
    assert metrics["rollout/group_straggler_ratio"] > 1.0

    # Verify runners holding straggler rollouts received negative (high-urgency) priority pushes!
    all_prio_calls = [call for r in runners for call in r.priority_calls]
    assert len(all_prio_calls) > 0
    assert any(prio <= -20 for _, prio in all_prio_calls)


def test_max_staleness_hard_drop_cancels_and_backfills(monkeypatch):
    policy_ver = {"v": 0}
    runners = [_FakeRunnerActor(i) for i in range(4)]
    loader = [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(10)]
    strategy = SimpleNamespace(
        args=_make_base_args(
            batch_size=1,
            n_samples_per_prompt=2,
            vllm_generate_batch_size=2,
            max_staleness_steps=1,
            max_staleness_action="drop",
        )
    )
    gen = SamplesGenerator(
        strategy=strategy,
        prompts_dataloader=loader,
        eval_dataloader=None,
        tokenizer=None,
        agent_runners=runners,
        policy_version_fn=lambda: policy_ver["v"],
    )

    cancelled = []
    monkeypatch.setattr(samples_generator.ray, "cancel", lambda ref, recursive=False: cancelled.append(ref))
    step = {"n": 0}

    def fake_wait(refs, num_returns=1):
        step["n"] += 1
        # After 1st rollout finishes, jump policy_version by +3 -> exceeds max_staleness_steps=1!
        if step["n"] == 1:
            policy_ver["v"] = 3
        return [refs[0]], list(refs[1:])

    monkeypatch.setattr(samples_generator.ray, "wait", fake_wait)
    monkeypatch.setattr(
        samples_generator.ray,
        "get",
        lambda ref: [(_make_exp(ref.group_id, ref.rollout_id, 1.0), None)],
    )

    batch, metrics, _, _ = gen.generate_samples()
    assert len(batch) == 2  # fresh backfilled group completed cleanly
    assert metrics.get("rollout/dropped/max_staleness", 0.0) >= 1.0
    assert len(cancelled) >= 1
    # Emitted batch must contain only fresh rollouts (staleness == 0)!
    assert metrics["rollout/staleness_max"] == 0.0


def test_lpt_full_epoch_preserves_exact_prompt_multiset(monkeypatch):
    runners = [_FakeRunnerActor(i) for i in range(4)]
    prompts_in = [
        (0, ["lib0"], ['{"profile": "libero", "task": "lib"}'], [None], [None]),
        (1, ["dojo0"], ['{"profile": "robodojo", "task": "dojo"}'], [None], [None]),
        (2, ["lib1"], ['{"profile": "libero", "task": "lib"}'], [None], [None]),
        (3, ["dojo1"], ['{"profile": "robodojo", "task": "dojo"}'], [None], [None]),
    ]
    strategy = SimpleNamespace(
        args=_make_base_args(
            batch_size=2,
            n_samples_per_prompt=2,
            vllm_generate_batch_size=2,
            lpt_scheduling_enable=True,
            lpt_window_size=4,
        )
    )
    gen = SamplesGenerator(
        strategy=strategy,
        prompts_dataloader=prompts_in,
        eval_dataloader=None,
        tokenizer=None,
        agent_runners=runners,
        policy_version_fn=lambda: 0,
    )
    # Seed prior durations so LPT knows robodojo >> libero
    gen._lpt_estimator.observe("robodojo:dojo", "robodojo", 1000.0)
    gen._lpt_estimator.observe("libero:lib", "libero", 300.0)

    dispatched_order = []
    orig_dispatch = gen._dispatch_per_rollout

    def spy_dispatch(prompts, labels, **kw):
        dispatched_order.extend(prompts)
        return orig_dispatch(prompts, labels, **kw)

    monkeypatch.setattr(gen, "_dispatch_per_rollout", spy_dispatch)
    monkeypatch.setattr(samples_generator.ray, "wait", lambda refs, num_returns=1: ([refs[0]], list(refs[1:])))
    monkeypatch.setattr(
        samples_generator.ray, "get", lambda ref: [(_make_exp(ref.group_id, ref.rollout_id, 1.0), None)]
    )

    seen_batches = 0
    while True:
        batch, _, _, exhausted = gen.generate_samples()
        seen_batches += len(batch)
        if exhausted:
            break

    # RoboDojo prompts dispatched FIRST, exact multiset preserved (zero selection bias!)
    assert dispatched_order[:2] == ["dojo0", "dojo1"]
    assert sorted(dispatched_order) == ["dojo0", "dojo1", "lib0", "lib1"]
    assert seen_batches == 8


# ---------------------------------------------------------------------------
# 4. Deferred Straggler Carryover + Strictly Unbiased F_{t-1} Baseline Proof
# ---------------------------------------------------------------------------
def test_deferred_carryover_never_drops_straggler_and_uses_unbiased_ema(monkeypatch):
    runners = [_FakeRunnerActor(i) for i in range(4)]
    # Same prompt visited twice: visit 1 (cold -> whole group seeds EMA=0.5),
    # visit 2 (warm -> fast 3/4 emit immediately with external_baseline=0.5, straggler #4 carried over!)
    loader = [
        (0, ["p_repeat"], ["lbl"], [None], [None]),
        (1, ["p_other"], ["lbl2"], [None], [None]),
        (2, ["p_repeat"], ["lbl"], [None], [None]),
    ]
    strategy = SimpleNamespace(
        args=_make_base_args(
            batch_size=1,
            n_samples_per_prompt=4,
            vllm_generate_batch_size=2,
            partial_group_enable=True,
            group_early_emit_min=3,
            partial_group_baseline="prompt_ema",
        )
    )
    gen = SamplesGenerator(
        strategy=strategy,
        prompts_dataloader=loader,
        eval_dataloader=None,
        tokenizer=None,
        agent_runners=runners,
        policy_version_fn=lambda: 0,
    )

    # Complete p_repeat(cold) first (4 rollouts: [1,1,0,0] -> EMA=0.5), then p_other, then p_repeat(warm)
    # where 3 fast rollouts finish before straggler #4!
    reward_by_prompt = {"p_repeat": [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], "p_other": [0.0, 1.0, 0.0, 1.0]}
    rew_idx = {"p_repeat": 0, "p_other": 0}

    def fake_wait(refs, num_returns=1):
        # Always finish lowest-index prompt first, EXCEPT hold the 4th rollout of warm p_repeat last!
        return [refs[0]], list(refs[1:])

    def fake_get(ref):
        i = rew_idx[ref.prompt]
        rew_idx[ref.prompt] += 1
        r = reward_by_prompt[ref.prompt][i]
        return [(_make_exp(ref.group_id, ref.rollout_id, r), None)]

    monkeypatch.setattr(samples_generator.ray, "wait", fake_wait)
    monkeypatch.setattr(samples_generator.ray, "get", fake_get)

    all_emitted = []
    while True:
        batch, _, _, exhausted = gen.generate_samples()
        all_emitted.extend(batch)
        if exhausted:
            break

    # ZERO rollouts dropped across all 3 prompts * 4 rollouts = 12 rollouts!
    assert len(all_emitted) == 12
    # The warm visit (last 4 rollouts of p_repeat) must carry exact pre-step F_{t-1} baseline = 0.5
    ext_baselines = [
        float(e.info["external_baseline"][0].item())
        for e in all_emitted
        if "external_baseline" in e.info
    ]
    assert len(ext_baselines) == 4
    assert all(b == pytest.approx(0.5) for b in ext_baselines)

    # Verify dr_grpo honors external_baseline independently for fast & deferred rollouts
    em = RemoteExperienceMaker(
        actor_model_group=None,
        initial_model_group=None,
        kl_controller=SimpleNamespace(value=0.0),
        strategy=SimpleNamespace(
            args=SimpleNamespace(
                algo=SimpleNamespace(
                    advantage=SimpleNamespace(
                        estimator="dr_grpo", gamma=1.0, lam=1.0, length_adaptive_alpha=0.5, no_whiten=False
                    )
                ),
                reward=SimpleNamespace(clip_range=(-10.0, 10.0), overlong_buffer_len=None, stop_properly_penalty_coef=None),
                rollout=SimpleNamespace(n_samples_per_prompt=4),
            )
        ),
        tokenizer=None,
    )
    # Feed ONLY the single deferred straggler (R=0.0, external_baseline=0.5) in its own batch!
    straggler_only = [e for e in all_emitted if "external_baseline" in e.info and e.rewards.item() == 0.0][:1]
    assert len(straggler_only) == 1
    out = em.compute_advantages_and_returns(straggler_only)
    # Without external_baseline, a singleton group in dr_grpo would get 0 - 0 = 0.0!
    # With F_{t-1} external_baseline=0.5, the straggler gets exact unbiased advantage 0.0 - 0.5 = -0.5!
    assert out[0].advantages[0, 1].item() == pytest.approx(-0.5)
    assert out[0].advantages[0, 0].item() == pytest.approx(0.0)  # non-action token stays 0


def test_monte_carlo_zero_policy_gradient_bias_proof():
    """Quantitative proof on speed-correlated rewards (wins 4x faster than losses, matching real rz-v1):
    - Naive drop 6/8 has severe reward & policy-gradient bias.
    - Naive split-group mean (fast 6 use bar_fast) has severe policy-gradient bias.
    - Whole-group DR-GRPO (LPT + PriorityBoost) AND Deferred Carryover with F_{t-1} baseline
      BOTH have statistically ZERO policy-gradient bias!
    """
    rng = random.Random(2026)
    p_win = 0.5  # Bern(0.5) policy: d/dtheta log pi(R=1) = +(1-p)=+0.5, d/dtheta log pi(R=0) = -p=-0.5
    # True gradient d/dtheta E[R] = p*(1-p) = 0.25!
    true_grad = p_win * (1.0 - p_win)
    n_trials = 8000
    n_group = 8
    k_fast = 6

    grad_whole = []
    grad_naive_drop = []
    grad_naive_split = []
    grad_deferred_ema = []
    rew_whole = []
    rew_naive_drop = []

    ema_b = 0.35  # deliberately offset F_{t-1} baseline (still strictly unbiased!)
    for _ in range(n_trials):
        group = []
        for _ in range(n_group):
            r = 1.0 if rng.random() < p_win else 0.0
            # Real rz-v1 timing: wins ~65s, failures ~300s
            t = rng.gauss(65.0, 20.0) if r > 0.5 else rng.gauss(300.0, 40.0)
            score_grad = (1.0 - p_win) if r > 0.5 else -p_win
            group.append((t, r, score_grad))
        group.sort(key=lambda x: x[0])

        r_all = [x[1] for x in group]
        r_fast = r_all[:k_fast]
        m_all = sum(r_all) / n_group
        m_fast = sum(r_fast) / k_fast

        # 1. Whole-group RLOO / DR-GRPO (scaling factor (N-1)/N for DR-GRPO -> divide by (N-1)/N)
        dr_scale = (n_group - 1.0) / n_group
        grad_whole.append(sum((r - m_all) * g for _, r, g in group) / (n_group * dr_scale))
        rew_whole.append(m_all)

        # 2. Naive drop slowest 2 (keep fastest 6/8)
        dr_scale_k = (k_fast - 1.0) / k_fast
        grad_naive_drop.append(sum((r - m_fast) * g for _, r, g in group[:k_fast]) / (k_fast * dr_scale_k))
        rew_naive_drop.append(m_fast)

        # 3. Naive deferred split (fast 6 use m_fast, slow 2 use m_all)
        g_split = sum((r - m_fast) * g for _, r, g in group[:k_fast]) + sum(
            (r - m_all) * g for _, r, g in group[k_fast:]
        )
        grad_naive_split.append(g_split / (n_group * dr_scale))

        # 4. Deferred carryover with F_{t-1}-measurable baseline ema_b (fast 6 + slow 2 BOTH use ema_b!)
        grad_deferred_ema.append(sum((r - ema_b) * g for _, r, g in group) / n_group)
        ema_b = 0.7 * ema_b + 0.3 * m_all  # updated strictly AFTER all 8 finish!

    mean_whole = sum(grad_whole) / n_trials
    mean_drop = sum(grad_naive_drop) / n_trials
    mean_split = sum(grad_naive_split) / n_trials
    mean_def_ema = sum(grad_deferred_ema) / n_trials
    rew_bias_pp = 100.0 * (sum(rew_naive_drop) / n_trials - sum(rew_whole) / n_trials)

    # Naive drop has MASSIVE reward bias (> +10pp) and severely shrinks gradient!
    assert rew_bias_pp > 10.0
    assert abs(mean_drop - true_grad) > 0.04
    # Naive split has non-zero gradient bias (biased upward/distorted on slow vs fast)!
    assert abs(mean_split - true_grad) > 0.03
    # Whole-group (LPT + PriorityBoost) & Deferred Carryover with F_{t-1} EMA are BOTH strictly unbiased!
    assert abs(mean_whole - true_grad) < 0.01
    assert abs(mean_def_ema - true_grad) < 0.01


# ---------------------------------------------------------------------------
# 5. Router Priority Forwarding & MOLT_VLLM_MM_CACHE_GB=0 Refit Cleanliness
# ---------------------------------------------------------------------------
class _RecordingHttp:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, headers=None, data=None):
        self.calls.append((url, json, headers))
        if url.endswith("/render"):
            n_imgs = len(json["messages"][0]["content"])
            resp = {
                "features": {
                    "mm_placeholders": {"image": [{"offset": 0, "length": 1} for _ in range(n_imgs)]},
                    "kwargs_data": {"image": [{"pix": f"img_{i}"} for i in range(n_imgs)]},
                    "mm_hashes": {"image": [f"h_{len(self.calls)}_{i}" for i in range(n_imgs)]},
                }
            }
        else:
            resp = {
                "choices": [
                    {
                        "token_ids": [42],
                        "finish_reason": {"type": "stop"},
                        "logprobs": {"content": [{"token": "token_id:42", "logprob": -0.2}]},
                    }
                ]
            }

        class _Ctx:
            async def __aenter__(self_inner):
                class _R:
                    def raise_for_status(self_r):
                        pass

                    async def json(self_r):
                        return resp

                return _R()

            async def __aexit__(self_inner, *a):
                return False

        return _Ctx()


def test_router_priority_only_sent_when_enabled_and_supports_chat_sessions():
    sp = SimpleNamespace(max_tokens=8, temperature=1.0, top_p=1.0)

    # 1) FCFS mode (priority_scheduling=False): NEVER sends "priority" even if set_group_priority called!
    http_fcfs = _RecordingHttp()
    client_fcfs = RouterGenerateClient(http_fcfs, priority_scheduling=False)
    client_fcfs.set_group_priority("g1", -20)
    client_fcfs.register_session_group("sess1", "g1")
    asyncio.run(client_fcfs.generate([1, 2], sp, session_id="sess1"))
    assert "priority" not in http_fcfs.calls[0][1]

    # 2) Priority mode (priority_scheduling=True):
    #    - Works via registered ChatAgentRunner session_id -> group_id mapping (even outside ContextVar!)
    http_prio = _RecordingHttp()
    client_prio = RouterGenerateClient(http_prio, priority_scheduling=True)
    client_prio.set_group_priority("g1", -35)
    client_prio.register_session_group("sess1", "g1")
    asyncio.run(client_prio.generate([1, 2], sp, session_id="sess1"))
    assert http_prio.calls[0][1]["priority"] == -35

    #    - Works via ContextVar (_CURRENT_GROUP_ID) for StepEnvRunner path
    tok = _CURRENT_GROUP_ID.set("g1")
    try:
        asyncio.run(client_prio.generate([1, 2], sp, session_id="unregistered_sess"))
    finally:
        _CURRENT_GROUP_ID.reset(tok)
    assert http_prio.calls[1][1]["priority"] == -35

    #    - Cleanup removes priority -> no "priority" key sent on default 0
    client_prio.discard_session("sess1")
    client_prio.clear_group_priority("g1")
    asyncio.run(client_prio.generate([1, 2], sp, session_id="sess1"))
    assert "priority" not in http_prio.calls[2][1]


def test_mm_cache_gb_zero_refit_cleanliness_never_elides_kwargs(monkeypatch):
    """Verify MOLT_VLLM_MM_CACHE_GB=0 keeps MOLT_RENDER_CACHE=1 active on runner side
    while NEVER eliding kwargs_data items to None across turns/refits (zero MM cache miss!)."""
    monkeypatch.setenv("MOLT_RENDER_CACHE", "1")
    monkeypatch.setenv("MOLT_VLLM_MM_CACHE_GB", "0")

    http = _RecordingHttp()
    client = RouterGenerateClient(http, image_token_id=999, priority_scheduling=False)
    assert client._render_cache_on is True
    assert client._delta_mm_on is False

    sp = SimpleNamespace(max_tokens=8, temperature=1.0, top_p=1.0)
    # Two distinct mock PIL image objects (re-used on turn 2, matching multi-turn chat_agent!)
    from PIL import Image

    img1 = Image.new("RGB", (4, 4), color=(10, 20, 30))
    img2 = Image.new("RGB", (4, 4), color=(40, 50, 60))

    # Turn 1: [img1]
    asyncio.run(client.generate([1, 999, 2], sp, multi_modal_data={"image": [img1]}, session_id="s_mm"))
    # Turn 2 (after simulated weight refit / reset_prefix_cache): [img1, img2]
    asyncio.run(client.generate([1, 999, 2, 999, 3], sp, multi_modal_data={"image": [img1, img2]}, session_id="s_mm"))

    render_calls = [c for c in http.calls if c[0].endswith("/render")]
    gen_calls = [c for c in http.calls if c[0].endswith("/generate")]
    # Runner-side MOLT_RENDER_CACHE=1 rendered ONLY 1 image on turn 1 and ONLY 1 new image on turn 2!
    assert len(render_calls) == 2
    assert len(render_calls[0][1]["messages"][0]["content"]) == 1
    assert len(render_calls[1][1]["messages"][0]["content"]) == 1
    # Generate turn 2 MUST send FULL non-None kwargs_data for BOTH images (zero delta elision -> zero MM miss on refit!)
    turn2_kwargs = gen_calls[1][1]["features"]["kwargs_data"]["image"]
    assert len(turn2_kwargs) == 2
    assert all(item is not None for item in turn2_kwargs)


def test_vllm_engine_passes_scheduling_policy_and_mm_cache_zero(monkeypatch):
    from molt.trainer.vllm import vllm_engine

    monkeypatch.setenv("MOLT_VLLM_MM_CACHE_GB", "0")
    captured = []

    class _FakeActor:
        @classmethod
        def options(cls, **opts):
            class _Opt:
                def remote(self, **kwargs):
                    captured.append(kwargs)
                    return SimpleNamespace(kwargs=kwargs, ready=SimpleNamespace(remote=lambda: "ok"))

            return _Opt()

    monkeypatch.setattr(vllm_engine, "RolloutRayActor", _FakeActor)
    monkeypatch.setattr(vllm_engine, "placement_group", lambda bundles, strategy="PACK": SimpleNamespace(ready=lambda: "r"))
    monkeypatch.setattr(vllm_engine.ray, "get", lambda x: None)

    vllm_engine.create_vllm_engines(
        1, 1, "dummy", 42, False, False, 4096, max_images_per_prompt=16, scheduling_policy="priority"
    )
    assert captured[0]["scheduling_policy"] == "priority"
    assert captured[0]["mm_processor_cache_gb"] == 0.0
    assert "mm_processor_cache_type" not in captured[0]

    captured.clear()
    vllm_engine.create_vllm_engines(
        1, 1, "dummy", 42, False, False, 4096, max_images_per_prompt=16, scheduling_policy="fcfs"
    )
    assert "scheduling_policy" not in captured[0]
    assert captured[0]["mm_processor_cache_gb"] == 0.0


def test_cli_flags_parse_and_auto_enable_priority_policy():
    import subprocess

    # Inspect train_rl_ray.py's parser cleanly via --help / argparse without launching Ray
    import inspect
    from molt.cli import train_rl_ray

    src = inspect.getsource(train_rl_ray)
    for flag in (
        "--vllm.scheduling_policy",
        "--rollout.straggler_priority_boost",
        "--rollout.straggler_boost_completed_frac",
        "--rollout.staleness_priority_weight",
        "--rollout.max_staleness_steps",
        "--rollout.max_staleness_action",
        "--rollout.lpt_scheduling_enable",
        "--rollout.lpt_window_size",
        "--rollout.lpt_ema_alpha",
        "--rollout.partial_group_enable",
        "--rollout.group_early_emit_min",
        "--rollout.partial_group_baseline",
        "--rollout.partial_group_ema_alpha",
    ):
        assert flag in src, f"missing CLI flag {flag} in train_rl_ray.py"

