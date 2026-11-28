# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for EvalDispatchScheduler and MOLT_DIRECT_ENGINE_PINNED load balancing."""

from __future__ import annotations

import json

from molt.trainer.rollout.eval_scheduler import (
    EvalDispatchScheduler,
    extract_profile,
    parse_profile_caps,
    pick_least_loaded_runners,
)


def test_eval_scheduler_caps_bursting_and_completion():
    items = []
    dmap = {}
    for i in range(6):
        p = f"robotwin/eval/demo_randomized/r{i}/eval"
        lbl = json.dumps({"episode": {"profile": "robotwin"}, "id": f"rt{i}", "split": "eval"})
        items.append((p, lbl, None, None))
        dmap[p] = 300.0 - i * 10
    for i in range(6):
        p = f"libero/eval/l{i}/eval"
        lbl = json.dumps({"episode": {"profile": "libero"}, "id": f"lb{i}", "split": "eval"})
        items.append((p, lbl, None, None))
        dmap[p] = 100.0 - i * 5

    sched = EvalDispatchScheduler(
        items,
        max_inflight=5,
        profile_caps=parse_profile_caps("robotwin:3,libero:4"),
        duration_map=dmap,
    )
    first_wave = []
    while (it := sched.next_dispatchable()) is not None:
        first_wave.append(it)
    assert len(first_wave) == 5
    assert sched.active["robotwin"] == 3
    assert sched.active["libero"] == 2
    rt_wave = [it.prompt for it in first_wave if it.profile == "robotwin"]
    assert rt_wave == [
        "robotwin/eval/demo_randomized/r0/eval",
        "robotwin/eval/demo_randomized/r1/eval",
        "robotwin/eval/demo_randomized/r2/eval",
    ]

    inflight = list(first_wave)
    completed = []
    while inflight:
        rt_items = [x for x in inflight if x.profile == "robotwin"]
        cur = rt_items[0] if rt_items else inflight[0]
        inflight.remove(cur)
        sched.mark_done(cur.profile, elapsed_seconds=10.0)
        completed.append(cur.prompt)
        while (nxt := sched.next_dispatchable()) is not None:
            inflight.append(nxt)
            assert sched.total_active <= 5
            assert sched.active["robotwin"] <= 3
            assert sched.active["libero"] <= 4
        if sched.active["robotwin"] == 0 and len(sched.queues["robotwin"]) == 0 and len(sched.queues["libero"]) > 0:
            assert sched.active["libero"] == 4

    assert len(completed) == 12
    assert sched.total_active == 0
    assert sched.total_completed == 12


def test_least_loaded_runner_balancing():
    actor_inflight = [2, 0, 1, 0]
    chosen, _ = pick_least_loaded_runners(2, actor_inflight, rr_cursor=0)
    assert chosen == [1, 3]
    assert actor_inflight == [2, 1, 1, 1]
    assert extract_profile('{"episode":{"profile":"robotwin"}}') == "robotwin"
    assert extract_profile("plain text") == "default"


def test_engine_pinned_balancing_prevents_black_hole_skew():
    actor_inflight = [0] * 16
    actor_inflight[0] = 1
    actor_inflight[4] = 1
    actor_inflight[8] = 1  # engine 0 total = 3
    actor_inflight[1] = 1  # engine 1 total = 1
    actor_inflight[2] = 1  # engine 2 total = 1
    actor_inflight[3] = 1  # engine 3 total = 1
    rr = 0
    picked_engines = []
    for _ in range(6):
        idxs, rr = pick_least_loaded_runners(1, actor_inflight, rr, num_engines=4)
        picked_engines.append(idxs[0] % 4)
    assert 0 not in picked_engines
    eng_totals = [sum(actor_inflight[i] for i in range(16) if i % 4 == e) for e in range(4)]
    assert eng_totals == [3, 3, 3, 3]
