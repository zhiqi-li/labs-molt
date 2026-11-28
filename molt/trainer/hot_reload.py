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

"""Step-boundary live hot-reload controller for RL training.

Watches an optional JSON control file (``--train.hot_reload_config <path>``) at exact
step boundaries only (never mid-microbatch or mid-backward). Tracks ``(mtime_ns, size,
ino)`` and ``sha256`` so unchanged files are a sub-millisecond no-op, enforces a strict
allowlist and range validation, never crashes a running training job on human typos or
I/O errors, and appends strict-JSON audit receipts to ``<path>.applied.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from molt.models.loss import validate_is_correction_config
from molt.utils.logging_utils import init_logger

logger = init_logger(__name__)

ALLOWED_HOT_RELOAD_KEYS: frozenset[str] = frozenset(
    {
        "actor_lr",
        "is_correction_mode",
        "is_correction_threshold",
        "vllm_generate_batch_size",
        "save_steps",
        "trigger_save_now",
        "save_nonce",
        "stop_after_step",
    }
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_bound(raw: Any) -> float:
    """Parse a numeric bound or string 'inf'/'-inf' for IS correction thresholds."""
    if _is_strict_number(raw):
        val = float(raw)
    elif isinstance(raw, str):
        key = raw.strip().lower()
        if key in {"inf", "+inf", "infinity", "+infinity"}:
            val = float("inf")
        elif key in {"-inf", "-infinity"}:
            val = float("-inf")
        else:
            raise ValueError(f"invalid numeric bound {raw!r}")
    else:
        raise ValueError(f"bound must be a number or 'inf'/'-inf', got {type(raw).__name__}")
    if math.isnan(val):
        raise ValueError("bound must not be NaN")
    return val


def _parse_is_threshold(raw: Any, gating: str) -> list[float]:
    """Normalize a JSON threshold (HIGH or [LOW, HIGH]) into [low, high] floats."""
    if isinstance(raw, (list, tuple)):
        if len(raw) == 1:
            low, high = float("-inf"), _parse_bound(raw[0])
        elif len(raw) == 2:
            low, high = _parse_bound(raw[0]), _parse_bound(raw[1])
        else:
            raise ValueError(f"expected scalar HIGH or 2-element [LOW, HIGH], got length {len(raw)}")
    else:
        low, high = float("-inf"), _parse_bound(raw)

    if low > high or low == float("inf") or high == float("-inf"):
        raise ValueError(f"invalid bounds [{low}, {high}]")
    if gating == "ratio" and high <= 0:
        raise ValueError(f"upper bound must be > 0 for ratio gating, got {high}")
    if gating != "ratio" and high < 0:
        raise ValueError(f"upper bound must be >= 0 for {gating} gating, got {high}")
    return [low, high]


def sanitize_for_json(value: Any) -> Any:
    """Convert non-finite floats to strings so receipts are strict RFC 8259 JSON."""
    if isinstance(value, float):
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        if math.isnan(value):
            return "nan"
        return value
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    return value


def apply_actor_lr_update(optimizer: torch.optim.Optimizer, scheduler: Any, new_lr: float) -> float:
    """Update every optimizer param_group LR and scheduler base_lrs in lockstep.

    Updates ``group["initial_lr"]``, ``scheduler.base_lrs``, ``group["lr"]`` at the
    current schedule position, and ``scheduler._last_lr`` so constant, warmup, and
    cosine schedulers honor ``new_lr`` on the very next optimizer step.
    """
    if not _is_strict_number(new_lr) or not math.isfinite(float(new_lr)) or float(new_lr) <= 0.0:
        raise ValueError(f"actor_lr must be a finite float > 0, got {new_lr!r}")
    lr_val = float(new_lr)

    old_base_lrs = (
        list(scheduler.base_lrs)
        if scheduler is not None and hasattr(scheduler, "base_lrs")
        else [float(group.get("initial_lr", group["lr"])) for group in optimizer.param_groups]
    )

    for group in optimizer.param_groups:
        group["initial_lr"] = lr_val

    if scheduler is None:
        for group in optimizer.param_groups:
            group["lr"] = lr_val
        return lr_val

    if hasattr(scheduler, "base_lrs"):
        scheduler.base_lrs = [lr_val for _ in optimizer.param_groups]

    if isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
        step = scheduler.last_epoch
        new_lrs = [
            float(base_lr) * float(lmbda(step)) for base_lr, lmbda in zip(scheduler.base_lrs, scheduler.lr_lambdas)
        ]
    elif hasattr(scheduler, "_get_closed_form_lr"):
        new_lrs = [float(val) for val in scheduler._get_closed_form_lr()]
    else:
        new_lrs = []
        for group, old_base in zip(optimizer.param_groups, old_base_lrs):
            if old_base and old_base > 0:
                new_lrs.append(float(group["lr"]) * (lr_val / float(old_base)))
            else:
                new_lrs.append(lr_val)

    for group, active_lr in zip(optimizer.param_groups, new_lrs):
        group["lr"] = active_lr
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = list(new_lrs)
    return float(new_lrs[0]) if new_lrs else lr_val


@dataclass(frozen=True)
class HotReloadContext:
    """Live runtime configuration snapshot used to validate incoming hot-reload patches."""

    rollout_batch_size: int
    is_correction_level: str
    is_correction_mode: str
    is_correction_gating: str
    is_correction_threshold: Optional[list[float]]
    partial_rollout_enable: bool = False
    routing_replay: bool = False
    score_centering_top_k: int = 0

    @classmethod
    def from_args(cls, args: Any) -> "HotReloadContext":
        adv = args.algo.advantage
        return cls(
            rollout_batch_size=int(args.rollout.batch_size),
            is_correction_level=str(adv.is_correction_level),
            is_correction_mode=str(adv.is_correction_mode),
            is_correction_gating=str(adv.is_correction_gating),
            is_correction_threshold=(
                list(adv.is_correction_threshold) if adv.is_correction_threshold is not None else None
            ),
            partial_rollout_enable=bool(getattr(args.train, "partial_rollout_enable", False)),
            routing_replay=bool(getattr(args.train, "routing_replay", False)),
            score_centering_top_k=int(getattr(adv, "score_centering_top_k", 0) or 0),
        )


@dataclass
class HotReloadPatch:
    """Validated step-boundary patch parsed from a changed hot-reload config file."""

    sha256: str
    actor_lr: Optional[float] = None
    is_correction_mode: Optional[str] = None
    is_correction_threshold: Optional[list[float]] = None
    vllm_generate_batch_size: Optional[int] = None
    save_steps: Optional[int] = None
    trigger_save_now: bool = False
    save_nonce: Optional[str] = None
    stop_after_step_set: bool = False
    stop_after_step: Optional[int] = None
    applied: dict[str, Any] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)

    @property
    def has_actor_updates(self) -> bool:
        return (
            self.actor_lr is not None
            or self.is_correction_mode is not None
            or self.is_correction_threshold is not None
        )


class HotReloadController:
    """File-backed step-boundary hot-reload watcher with dedup, validation, and audit receipts."""

    def __init__(self, config_path: Optional[str]) -> None:
        self.config_path: Optional[Path] = Path(config_path) if config_path else None
        self.receipt_path: Optional[Path] = Path(f"{config_path}.applied.jsonl") if config_path else None
        self._last_stat_sig: Optional[tuple[int, int, int]] = None
        self._last_sha256: Optional[str] = None
        self._consumed_save_tokens: set[str] = set()
        self._last_io_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.config_path is not None

    def poll(self, *, global_step: int, context: HotReloadContext) -> Optional[HotReloadPatch]:
        """Inspect the control file if present and changed since the last poll.

        Returns a validated ``HotReloadPatch`` when new file content is observed, or
        ``None`` when hot-reload is disabled, the file is missing/unchanged, or the
        file could not be parsed as a JSON object (in which case a warning is logged
        and a rejection receipt is recorded without raising).
        """
        if self.config_path is None:
            return None

        try:
            st = os.stat(self.config_path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            err = f"stat failed: {exc}"
            if err != self._last_io_error:
                self._last_io_error = err
                logger.warning(f"[HotReload] Could not stat {self.config_path}: {exc}")
            return None

        stat_sig = (st.st_mtime_ns, st.st_size, st.st_ino)
        if stat_sig == self._last_stat_sig:
            return None

        try:
            raw = self.config_path.read_bytes()
        except OSError as exc:
            err = f"read failed: {exc}"
            if err != self._last_io_error:
                self._last_io_error = err
                logger.warning(f"[HotReload] Could not read {self.config_path}: {exc}")
            return None

        self._last_io_error = None
        self._last_stat_sig = stat_sig
        sha256 = hashlib.sha256(raw).hexdigest()
        if sha256 == self._last_sha256:
            return None
        self._last_sha256 = sha256

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            reason = f"malformed JSON: {exc}"
            logger.warning(f"[HotReload] Ignoring {self.config_path} at step {global_step}: {reason}")
            self.write_receipt(step=global_step, sha256=sha256, applied={}, rejected={"_error": reason})
            return None

        if not isinstance(payload, dict):
            reason = f"root must be a JSON object, got {type(payload).__name__}"
            logger.warning(f"[HotReload] Ignoring {self.config_path} at step {global_step}: {reason}")
            self.write_receipt(step=global_step, sha256=sha256, applied={}, rejected={"_error": reason})
            return None

        return self._validate_payload(payload, sha256=sha256, context=context)

    def _validate_payload(
        self,
        payload: dict[str, Any],
        *,
        sha256: str,
        context: HotReloadContext,
    ) -> HotReloadPatch:
        patch = HotReloadPatch(sha256=sha256)

        for key in payload:
            if key not in ALLOWED_HOT_RELOAD_KEYS:
                patch.rejected[key] = "unknown key (not in hot-reload allowlist)"

        # 1. actor_lr
        if "actor_lr" in payload:
            raw_lr = payload["actor_lr"]
            if not _is_strict_number(raw_lr) or not math.isfinite(float(raw_lr)) or float(raw_lr) <= 0.0:
                patch.rejected["actor_lr"] = f"must be a finite float > 0, got {raw_lr!r}"
            else:
                patch.actor_lr = float(raw_lr)
                patch.applied["actor_lr"] = patch.actor_lr

        # 2. is_correction_mode & is_correction_threshold (validated atomically as a pair)
        has_is_mode = "is_correction_mode" in payload
        has_is_thresh = "is_correction_threshold" in payload
        if has_is_mode or has_is_thresh:
            if context.is_correction_level == "off":
                msg = "cannot hot-reload IS correction when is_correction_level='off'"
                if has_is_mode:
                    patch.rejected["is_correction_mode"] = msg
                if has_is_thresh:
                    patch.rejected["is_correction_threshold"] = msg
            else:
                parsed_mode: Optional[str] = None
                parsed_thresh: Optional[list[float]] = None
                mode_ok = True
                thresh_ok = True

                if has_is_mode:
                    raw_mode = payload["is_correction_mode"]
                    if not isinstance(raw_mode, str) or raw_mode not in {"mask", "clip", "trunc"}:
                        patch.rejected["is_correction_mode"] = (
                            f"must be one of 'mask'|'clip'|'trunc', got {raw_mode!r}"
                        )
                        mode_ok = False
                    else:
                        parsed_mode = raw_mode

                if has_is_thresh:
                    try:
                        parsed_thresh = _parse_is_threshold(
                            payload["is_correction_threshold"], context.is_correction_gating
                        )
                    except ValueError as exc:
                        patch.rejected["is_correction_threshold"] = str(exc)
                        thresh_ok = False

                if mode_ok and thresh_ok:
                    candidate_mode = parsed_mode if has_is_mode else context.is_correction_mode
                    candidate_thresh = parsed_thresh if has_is_thresh else context.is_correction_threshold
                    try:
                        validate_is_correction_config(
                            context.is_correction_level,
                            candidate_mode,
                            context.is_correction_gating,
                            candidate_thresh,
                        )
                    except ValueError as exc:
                        if has_is_mode:
                            patch.rejected["is_correction_mode"] = str(exc)
                        if has_is_thresh:
                            patch.rejected["is_correction_threshold"] = str(exc)
                    else:
                        if has_is_mode:
                            patch.is_correction_mode = parsed_mode
                            patch.applied["is_correction_mode"] = parsed_mode
                        if has_is_thresh:
                            patch.is_correction_threshold = parsed_thresh
                            patch.applied["is_correction_threshold"] = sanitize_for_json(parsed_thresh)

        # 3. vllm_generate_batch_size
        if "vllm_generate_batch_size" in payload:
            raw_bs = payload["vllm_generate_batch_size"]
            if not _is_strict_int(raw_bs):
                patch.rejected["vllm_generate_batch_size"] = f"must be an integer, got {raw_bs!r}"
            elif raw_bs < context.rollout_batch_size:
                patch.rejected["vllm_generate_batch_size"] = (
                    f"must be >= rollout.batch_size ({context.rollout_batch_size}), got {raw_bs}"
                )
            elif raw_bs > context.rollout_batch_size and not context.partial_rollout_enable and context.routing_replay:
                patch.rejected["vllm_generate_batch_size"] = (
                    "cannot exceed rollout.batch_size when routing_replay is enabled "
                    "(incompatible with partial_rollout_enable)"
                )
            elif (
                raw_bs > context.rollout_batch_size
                and not context.partial_rollout_enable
                and context.is_correction_level == "off"
                and context.score_centering_top_k <= 0
            ):
                patch.rejected["vllm_generate_batch_size"] = (
                    "cannot exceed rollout.batch_size without IS correction or score_centering"
                )
            else:
                patch.vllm_generate_batch_size = raw_bs
                patch.applied["vllm_generate_batch_size"] = raw_bs

        # 4. save_steps
        if "save_steps" in payload:
            raw_save_steps = payload["save_steps"]
            if not _is_strict_int(raw_save_steps) or raw_save_steps < 1:
                patch.rejected["save_steps"] = f"must be an integer >= 1, got {raw_save_steps!r}"
            else:
                patch.save_steps = raw_save_steps
                patch.applied["save_steps"] = raw_save_steps

        # 5. save_nonce + trigger_save_now (one-shot deduplicated by save_nonce or file sha256)
        nonce_str: Optional[str] = None
        nonce_valid = True
        if "save_nonce" in payload:
            raw_nonce = payload["save_nonce"]
            if raw_nonce is None:
                nonce_str = None
            elif (isinstance(raw_nonce, str) and raw_nonce.strip()) or _is_strict_int(raw_nonce):
                nonce_str = str(raw_nonce)
            else:
                patch.rejected["save_nonce"] = f"must be a non-empty string or int, got {raw_nonce!r}"
                nonce_valid = False

        if "trigger_save_now" in payload:
            raw_save_now = payload["trigger_save_now"]
            if not isinstance(raw_save_now, bool):
                patch.rejected["trigger_save_now"] = f"must be a boolean, got {raw_save_now!r}"
            elif raw_save_now:
                if not nonce_valid:
                    patch.rejected["trigger_save_now"] = "skipped due to invalid save_nonce"
                else:
                    token = f"nonce:{nonce_str}" if nonce_str is not None else f"sha256:{sha256}"
                    if token in self._consumed_save_tokens:
                        logger.info(f"[HotReload] trigger_save_now already consumed ({token}); skipping.")
                    else:
                        self._consumed_save_tokens.add(token)
                        patch.trigger_save_now = True
                        patch.save_nonce = nonce_str
                        patch.applied["trigger_save_now"] = True
                        if nonce_str is not None:
                            patch.applied["save_nonce"] = nonce_str

        # 6. stop_after_step
        if "stop_after_step" in payload:
            raw_stop = payload["stop_after_step"]
            if raw_stop is None:
                patch.stop_after_step_set = True
                patch.stop_after_step = None
                patch.applied["stop_after_step"] = None
            elif not _is_strict_int(raw_stop) or raw_stop < 1:
                patch.rejected["stop_after_step"] = f"must be an integer >= 1 or null, got {raw_stop!r}"
            else:
                patch.stop_after_step_set = True
                patch.stop_after_step = raw_stop
                patch.applied["stop_after_step"] = raw_stop

        return patch

    def write_receipt(
        self,
        *,
        step: int,
        sha256: str,
        applied: dict[str, Any],
        rejected: dict[str, str],
    ) -> None:
        """Append one strict-JSON audit receipt line to ``<config_path>.applied.jsonl``."""
        if self.receipt_path is None:
            return
        record = {
            "step": int(step),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sha256": sha256,
            "applied": sanitize_for_json(applied),
            "rejected": sanitize_for_json(rejected),
        }
        line = json.dumps(record, allow_nan=False, sort_keys=False) + "\n"
        try:
            self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipt_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        except OSError as exc:
            logger.warning(f"[HotReload] Failed to write audit receipt {self.receipt_path}: {exc}")
