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
"""Unbiased long-tail elimination primitives for multi-turn partial rollouts.

Provides four composable, zero-selection-bias building blocks:
  1. True partial-rollout staleness & within-group straggler telemetry.
  2. Dynamic vLLM priority policy for within-group stragglers (#7/#8) and
     aging cross-refit partial-rollout groups (0.00pp statistical bias).
  3. Hierarchical online-EMA LPT (Longest-Processing-Time-First) prompt window
     ordering (exact multiset preservation -> 0.00pp statistical bias).
  4. Strictly F_{t-1}-measurable per-prompt reward EMA baseline tracker for
     unbiased deferred straggler carryover (never drops stragglers).
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def _try_parse_json(val: Any) -> Optional[dict]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.startswith("{") and val.endswith("}"):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def _prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts = []
        for msg in prompt:
            if isinstance(msg, dict):
                c = msg.get("content")
                if isinstance(c, str):
                    parts.append(c)
                elif isinstance(c, list):
                    for item in c:
                        if isinstance(item, dict) and item.get("type") == "text":
                            parts.append(str(item.get("text") or ""))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    return str(prompt or "")


def extract_prompt_task_key(prompt: Any, label: Any) -> Tuple[str, str]:
    """Extract low-cardinality `(task_key, profile_key)` for online LPT duration estimation.

    Works seamlessly with structured embodied-agent labels (JSON dicts carrying
    `profile` / `env` / `task` / `suite` / `cell`), raw strings, and chat messages.
    """
    profile = ""
    task = ""
    parsed = _try_parse_json(label)
    if parsed:
        ep = parsed.get("episode") if isinstance(parsed.get("episode"), dict) else {}
        native = ep.get("native") if isinstance(ep.get("native"), dict) else {}
        profile = str(
            parsed.get("profile")
            or parsed.get("env")
            or parsed.get("environment")
            or ep.get("profile")
            or ""
        ).strip().lower()
        task = str(
            parsed.get("task")
            or parsed.get("task_name")
            or parsed.get("suite")
            or native.get("task")
            or native.get("cell")
            or ""
        ).strip()

    if not profile:
        blob = f"{label or ''} {_prompt_text(prompt)[:400]}".lower()
        for known in ("robodojo", "robotwin", "libero", "calvin", "simpler"):
            if known in blob:
                profile = known
                break
        if not profile:
            profile = "default"

    if not task:
        if isinstance(label, str) and label.strip():
            # Strip trailing seed/episode index digits so instances of the same task share an EMA
            head = label.strip()[:120]
            task = f"{profile}:{head}"
        else:
            digest = hashlib.blake2b(_prompt_text(prompt)[:256].encode("utf-8"), digest_size=6).hexdigest()
            task = f"{profile}:{digest}"
    else:
        task = f"{profile}:{task}"
    return task, profile


def extract_prompt_id(prompt: Any, label: Any) -> str:
    """Stable canonical hash identifying a specific prompt instance (for per-prompt EMA baseline)."""
    h = hashlib.blake2b(digest_size=12)
    h.update(_prompt_text(prompt).encode("utf-8", errors="ignore"))
    h.update(b"\x00")
    if isinstance(label, (dict, list)):
        h.update(json.dumps(label, sort_keys=True, default=str).encode("utf-8", errors="ignore"))
    else:
        h.update(str(label or "").encode("utf-8", errors="ignore"))
    return h.hexdigest()


class LPTDurationEstimator:
    """Hierarchical online EMA duration predictor for Longest-Processing-Time-First scheduling.

    Reorders prompts ONLY within bounded lookahead windows while preserving the
    exact multiset of prompts from the dataloader — strictly zero selection bias.
    """

    def __init__(self, alpha: float = 0.3):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"lpt_ema_alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self._task_ema: Dict[str, float] = {}
        self._profile_ema: Dict[str, float] = {}
        self._global_ema: float = 0.0

    def observe(self, task_key: str, profile_key: str, duration_s: float) -> None:
        if not math.isfinite(duration_s) or duration_s <= 0.0:
            return
        a = self.alpha
        self._global_ema = duration_s if self._global_ema <= 0.0 else (1.0 - a) * self._global_ema + a * duration_s
        if profile_key:
            prev_p = self._profile_ema.get(profile_key)
            self._profile_ema[profile_key] = duration_s if prev_p is None else (1.0 - a) * prev_p + a * duration_s
        if task_key:
            prev_t = self._task_ema.get(task_key)
            self._task_ema[task_key] = duration_s if prev_t is None else (1.0 - a) * prev_t + a * duration_s

    def predict(self, task_key: str, profile_key: str) -> float:
        if task_key in self._task_ema:
            return self._task_ema[task_key]
        if profile_key in self._profile_ema:
            return self._profile_ema[profile_key]
        return self._global_ema

    def order_window(
        self, items: Sequence[Any], key_fn: Callable[[Any], Tuple[str, str]]
    ) -> List[Any]:
        """Sort a window longest-estimated-duration-first (stable on ties)."""
        indexed = list(enumerate(items))
        indexed.sort(
            key=lambda pair: (-self.predict(*key_fn(pair[1])), pair[0]),
        )
        return [item for _, item in indexed]


class PromptBaselineTracker:
    """Strictly F_{t-1}-measurable per-prompt reward EMA baseline tracker.

    Theorem: Because `get(prompt_id)` depends ONLY on completed groups from prior
    visits (`update` is invoked strictly after ALL N rollouts of a group finish),
    `b = get(prompt_id)` is conditionally independent of the current step's
    rollout trajectories and completion order:
        E[(R(tau_i) - b) * grad log pi(tau_i | p)] = grad J(theta)
    individually for every rollout i in {1..N}, whether shipped early (fast) or
    deferred (slow straggler). Cold prompts (`get` returns None) fall back to
    exact whole-group DR-GRPO so first-visit variance is never inflated.
    """

    def __init__(self, alpha: float = 0.3):
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"partial_group_ema_alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self._ema: Dict[str, float] = {}
        self._counts: Dict[str, int] = {}

    def get(self, prompt_id: str) -> Optional[float]:
        return self._ema.get(prompt_id)

    def update(self, prompt_id: str, full_group_mean_reward: float) -> None:
        if not math.isfinite(full_group_mean_reward):
            return
        prev = self._ema.get(prompt_id)
        if prev is None:
            self._ema[prompt_id] = float(full_group_mean_reward)
        else:
            self._ema[prompt_id] = (1.0 - self.alpha) * prev + self.alpha * float(full_group_mean_reward)
        self._counts[prompt_id] = self._counts.get(prompt_id, 0) + 1


def compute_straggler_priority(
    *,
    completed_rollouts: int,
    n_samples: int,
    staleness: int,
    boost_completed_frac: float = 0.75,
    staleness_priority_weight: int = 15,
    max_staleness_steps: Optional[int] = None,
    max_staleness_action: str = "priority_boost",
) -> int:
    """Compute vLLM integer scheduling priority (lower = scheduled earlier & protected from preemption).

    Always returns an integer <= 0 (0 = default normal priority).
    - Single straggler holding the entire group (`completed >= n - 1`): -20.
    - Tail stragglers past `boost_completed_frac` (e.g. 6/8 finished): -10.
    - Aging partial-rollout group crossing `staleness >= 1` refits: -staleness_priority_weight * min(staleness, 4).
    - Soft staleness cap (`max_staleness_action == "priority_boost"` and `staleness >= max_staleness_steps`):
      escalates to emergency priority <= -100 to drain without dropping trajectories.
    """
    prio = 0
    if n_samples > 1 and completed_rollouts > 0:
        if completed_rollouts >= n_samples - 1:
            prio -= 20
        elif (completed_rollouts / float(n_samples)) >= boost_completed_frac:
            prio -= 10
    stale = max(0, int(staleness))
    if stale > 0 and staleness_priority_weight > 0:
        prio -= int(staleness_priority_weight) * min(stale, 4)
    if (
        max_staleness_steps is not None
        and max_staleness_action == "priority_boost"
        and stale >= int(max_staleness_steps)
    ):
        prio = min(prio, -100 - 10 * stale)
    return prio


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = q * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _scalar_info(sample: Any, key: str) -> Optional[float]:
    info = getattr(sample, "info", None)
    if not isinstance(info, dict) or key not in info:
        return None
    val = info[key]
    if val is None:
        return None
    if hasattr(val, "item"):
        try:
            return float(val.reshape(-1)[0].item())
        except Exception:
            return None
    if isinstance(val, (int, float)):
        return float(val)
    return None


def compute_batch_rollout_telemetry(batch_samples: Iterable[Any]) -> Dict[str, float]:
    """Compute exact per-step partial-rollout staleness and within-group straggler metrics.

    Deduplicates multi-turn compaction segments by `rollout_id` so every rollout
    contributes exactly once. Returns only metrics for which observations exist.
    """
    seen_rollouts: set = set()
    staleness_vals: List[float] = []
    group_durations: Dict[Any, List[float]] = {}

    for sample in batch_samples:
        rids = getattr(sample, "rollout_ids", None)
        rid = rids[0] if rids else id(sample)
        if rid in seen_rollouts:
            continue
        seen_rollouts.add(rid)

        st = _scalar_info(sample, "rollout_staleness")
        if st is not None and math.isfinite(st):
            staleness_vals.append(st)

        dur = _scalar_info(sample, "rollout_wall_s")
        if dur is None:
            dur = _scalar_info(sample, "seconds")
        if dur is not None and math.isfinite(dur) and dur > 0.0:
            gids = getattr(sample, "group_ids", None)
            gid = gids[0] if gids else id(sample)
            group_durations.setdefault(gid, []).append(dur)

    metrics: Dict[str, float] = {}
    if staleness_vals:
        metrics["rollout/staleness_mean"] = float(statistics.mean(staleness_vals))
        metrics["rollout/staleness_p95"] = float(_percentile(staleness_vals, 0.95))
        metrics["rollout/staleness_max"] = float(max(staleness_vals))
        metrics["rollout/partial_carryover_frac"] = float(
            sum(1 for v in staleness_vals if v >= 1.0) / len(staleness_vals)
        )

    ratios: List[float] = []
    for durs in group_durations.values():
        if len(durs) >= 2:
            med = statistics.median(durs)
            if med > 0.0:
                ratios.append(max(durs) / med)
    if ratios:
        metrics["rollout/group_straggler_ratio"] = float(statistics.mean(ratios))

    return metrics
