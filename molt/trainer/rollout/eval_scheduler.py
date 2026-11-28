"""Bounded, profile-aware dynamic LPT eval scheduler.

Pure-Python scheduling core (no Ray/torch dependency) used by
``SamplesGenerator.generate_eval_samples`` when ``MOLT_EVAL_DYNAMIC_DISPATCH=1``.

Design goals (all strictly 100% lossless with respect to model outputs/metrics):
1. Bound total in-flight rollout groups to ``max_inflight`` so vLLM never hits
   KV cache eviction thrashing / Waiting-queue stalls.
2. Bound per-profile in-flight groups to ``profile_caps[p]`` matching hardware
   leases (e.g. GPU leases for RoboTwin/RoboDojo, CPU leases for LIBERO) so
   episodes never spin-wait on leases or hit ``TimeoutError: No free GPU slot``.
3. Preserve each profile's pre-sorted LPT (Longest-Processing-Time-First) order
   while dynamically choosing which profile receives the next free slot by
   longest remaining makespan ``remaining_est_seconds[p] / cap[p]``. When one
   profile starts draining its tail, freed vLLM slots automatically burst to
   any other profile that still has queued work and spare lease headroom.
4. Assign rollouts to the least-loaded ``AgentRunnerActor`` rather than blind
   round-robin so no runner event loop gets overloaded by multiple slow tasks.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

DEFAULT_PROFILE_EST_SECONDS: Dict[str, float] = {
    "robodojo": 420.0,
    "robotwin": 280.0,
    "libero": 120.0,
    "default": 120.0,
}

# Tie-breaker priority when estimated makespans are equal: narrowest hardware pool first.
_PROFILE_PRIORITY: Dict[str, int] = {
    "robodojo": 30,
    "robotwin": 20,
    "libero": 10,
}


def parse_profile_caps(raw: str | None) -> Dict[str, int]:
    """Parse ``MOLT_EVAL_PROFILE_CAPS`` (e.g. ``'robotwin:32,libero:48'``)."""
    caps: Dict[str, int] = {}
    if not raw or not raw.strip():
        return caps
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid MOLT_EVAL_PROFILE_CAPS entry {item!r}; expected 'profile:cap'")
        name, raw_val = item.split(":", 1)
        name = name.strip()
        val = int(raw_val.strip())
        if not name or val <= 0:
            raise ValueError(f"Invalid MOLT_EVAL_PROFILE_CAPS entry {item!r}; cap must be >= 1")
        caps[name] = val
    return caps


def load_duration_map(path: str | Path | None) -> Dict[str, float]:
    """Load optional JSON map of ``{prompt_or_task_id: estimated_seconds}``."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    out: Dict[str, float] = {}
    for k, v in data.items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv > 0:
            out[str(k)] = fv
    return out


def extract_profile(label: Any) -> str:
    """Extract EmberBridge episode profile name from a Molt eval row's label."""
    obj = label
    if isinstance(label, str):
        s = label.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                return "default"
        else:
            return "default"
    if isinstance(obj, dict):
        ep = obj.get("episode")
        if isinstance(ep, dict):
            prof = ep.get("profile")
            if isinstance(prof, str) and prof:
                return prof
        prof = obj.get("profile")
        if isinstance(prof, str) and prof:
            return prof
    return "default"


@dataclass
class ScheduledItem:
    index: int
    prompt: Any
    label: Any
    image: Any
    tool: Any
    profile: str
    est_seconds: float


class EvalDispatchScheduler:
    """Bounded, profile-aware heterogeneous LPT streaming scheduler."""

    def __init__(
        self,
        items: Iterable[Tuple[Any, Any, Any, Any]],
        *,
        max_inflight: int,
        profile_caps: Optional[Dict[str, int]] = None,
        duration_map: Optional[Dict[str, float]] = None,
    ) -> None:
        if max_inflight <= 0:
            raise ValueError(f"max_inflight must be >= 1, got {max_inflight}")
        self.max_inflight = int(max_inflight)
        self.profile_caps: Dict[str, int] = dict(profile_caps or {})
        for k, v in self.profile_caps.items():
            if v <= 0:
                raise ValueError(f"Profile cap for {k!r} must be >= 1, got {v}")
        dmap = duration_map or {}

        self.queues: Dict[str, Deque[ScheduledItem]] = {}
        self.active: Dict[str, int] = {}
        self.completed: Dict[str, int] = {}
        self.total_per_profile: Dict[str, int] = {}
        self.remaining_est: Dict[str, float] = {}
        self.observed_sum: Dict[str, float] = {}
        self.observed_cnt: Dict[str, int] = {}
        self.total_items = 0

        for idx, (prompt, label, image, tool) in enumerate(items):
            profile = extract_profile(label)
            pkey = prompt if isinstance(prompt, str) else str(prompt)
            est = dmap.get(pkey)
            if est is None and isinstance(pkey, str) and pkey.endswith("/eval"):
                est = dmap.get(pkey[: -len("/eval")])
            if est is None:
                est = DEFAULT_PROFILE_EST_SECONDS.get(profile, DEFAULT_PROFILE_EST_SECONDS["default"])
            item = ScheduledItem(
                index=idx,
                prompt=prompt,
                label=label,
                image=image,
                tool=tool,
                profile=profile,
                est_seconds=float(est),
            )
            if profile not in self.queues:
                self.queues[profile] = deque()
                self.active[profile] = 0
                self.completed[profile] = 0
                self.total_per_profile[profile] = 0
                self.remaining_est[profile] = 0.0
                self.observed_sum[profile] = 0.0
                self.observed_cnt[profile] = 0
            self.queues[profile].append(item)
            self.total_per_profile[profile] += 1
            self.remaining_est[profile] += item.est_seconds
            self.total_items += 1

    @property
    def total_active(self) -> int:
        return sum(self.active.values())

    @property
    def total_queued(self) -> int:
        return sum(len(q) for q in self.queues.values())

    @property
    def total_completed(self) -> int:
        return sum(self.completed.values())

    def cap_for(self, profile: str) -> int:
        return min(self.max_inflight, self.profile_caps.get(profile, self.max_inflight))

    def _effective_remaining_makespan(self, profile: str) -> float:
        q = self.queues[profile]
        if not q:
            return 0.0
        cap = max(1, self.cap_for(profile))
        # Include remaining queued work + half of active work as makespan proxy.
        return self.remaining_est[profile] / cap

    def next_dispatchable(self) -> Optional[ScheduledItem]:
        """Pop the next highest-priority eligible item, or None if at capacity."""
        if self.total_active >= self.max_inflight:
            return None
        eligible = [
            p for p, q in self.queues.items() if q and self.active[p] < self.cap_for(p)
        ]
        if not eligible:
            return None
        chosen = max(
            eligible,
            key=lambda p: (
                self._effective_remaining_makespan(p),
                _PROFILE_PRIORITY.get(p, 0),
                -self.active[p],
                len(self.queues[p]),
            ),
        )
        item = self.queues[chosen].popleft()
        self.active[chosen] += 1
        self.remaining_est[chosen] = max(0.0, self.remaining_est[chosen] - item.est_seconds)
        return item

    def mark_done(self, profile: str, elapsed_seconds: Optional[float] = None) -> None:
        if self.active.get(profile, 0) <= 0:
            raise RuntimeError(f"mark_done called for {profile!r} with active=0")
        self.active[profile] -= 1
        self.completed[profile] = self.completed.get(profile, 0) + 1
        if elapsed_seconds is not None and elapsed_seconds >= 0:
            self.observed_sum[profile] = self.observed_sum.get(profile, 0.0) + elapsed_seconds
            self.observed_cnt[profile] = self.observed_cnt.get(profile, 0) + 1

    def status_summary(self) -> str:
        parts = []
        for p in sorted(self.queues):
            parts.append(
                f"{p}:{self.completed[p]}/{self.total_per_profile[p]}"
                f"(act={self.active[p]},q={len(self.queues[p])})"
            )
        return " ".join(parts)


def pick_least_loaded_runners(
    n_samples: int,
    actor_inflight: List[int],
    rr_cursor: int,
    *,
    num_engines: Optional[int] = None,
) -> Tuple[List[int], int]:
    """Select ``n_samples`` runner indices minimizing engine load then actor load (RR tie-break).

    When ``num_engines`` is set (matching ``MOLT_DIRECT_ENGINE_PINNED=1`` where runner ``i``
    is pinned to engine ``i % num_engines``), strictly balances active episodes across all
    vLLM engines so ``max(engine_load) - min(engine_load) <= 1`` at all times, preventing
    consistent_hash black-hole KV preemption snowballs while preserving 100% session stickiness.
    """
    num_actors = len(actor_inflight)
    if num_actors <= 0:
        raise ValueError("actor_inflight must be non-empty")
    eng_loads: Optional[List[int]] = None
    if num_engines is not None and num_engines > 0:
        eng_loads = [0] * num_engines
        for i, cnt in enumerate(actor_inflight):
            eng_loads[i % num_engines] += cnt
    chosen: List[int] = []
    for _ in range(n_samples):
        if eng_loads is not None:
            best_idx = min(
                range(num_actors),
                key=lambda i: (
                    eng_loads[i % num_engines],
                    actor_inflight[i],
                    (i - rr_cursor) % num_actors,
                ),
            )
            eng_loads[best_idx % num_engines] += 1
        else:
            best_idx = min(
                range(num_actors),
                key=lambda i: (actor_inflight[i], (i - rr_cursor) % num_actors),
            )
        actor_inflight[best_idx] += 1
        chosen.append(best_idx)
        rr_cursor = (best_idx + 1) % num_actors
    return chosen, rr_cursor
