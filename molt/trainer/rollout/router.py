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

"""Real vllm-router in front of the engine servers, + the rollout transport over it.

The router load-balances the engines' OpenAI API (default cache_aware: each request follows its token
prefix to the engine already serving that rollout while load is even, else the shortest queue); weight
sync bypasses it (NCCL to the engines). Everything the runners generate goes over HTTP through the router via
one client, ``RouterGenerateClient.generate(token_ids, sp, mm) -> (RequestOutput, off_policy_len)``:
token-in / token-out over vLLM's ``/inference/v1/generate`` (VLM images are rendered server-side
first, over ``/v1/chat/completions/render``, for their mm features). Both the StepEnvRunner and the
chat server (``_chat_server``) share it. These custom routes survive the router verbatim, unlike the
OpenAI ``/v1/*`` routes whose token_ids the router schema-strips.

``AgentRunnerActor`` is the rollout driver process running those runners against the router; the
trainer round-robins prompts across a list of them (``--rollout.num_runners``).
"""

import asyncio
import base64
import contextvars
import hashlib
import io
import json
import os
import socket
import time
from collections import OrderedDict
from copy import deepcopy
from types import SimpleNamespace
from typing import Optional
from uuid import uuid4

import aiohttp
import numpy as np
import ray

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


def _fast_json_dumps(payload) -> bytes:
    """Serialize large token_ids / features payloads using orjson when installed (15-30x faster, GIL-free)."""
    if _orjson is not None:
        return _orjson.dumps(payload)
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")

# Active rollout group id for the current asyncio task (set by AgentRunnerActor.run_group).
# Lets RouterGenerateClient resolve dynamic straggler/aging priority transparently for both
# StepEnvRunner (direct call) and ChatAgentRunner (session registered at execute()).
_CURRENT_GROUP_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "molt_current_group_id", default=None
)


@ray.remote(num_cpus=1)
class VllmRouterActor:
    """Runs the real vllm-router (Rust) as a subprocess over the given engine URLs.

    The Rust router's ``start()`` blocks while holding the GIL, so it CANNOT run on a thread inside
    this actor: the daemon thread never gives the GIL back, the actor's MainThread can't finish
    ``Thread.start()``, ``__init__`` never returns, and the actor hangs forever in PENDING_CREATION.
    So it gets its own process (own GIL, blocks freely); the actor just supervises it and reports the
    URL. Weight sync bypasses the router (NCCL straight to the engines).

    Both listen ports are taken from the kernel rather than left at the router's defaults (30000 /
    29000): a router leaked by a killed job keeps those bound, and every later job landing on that
    node then dies at startup — the metrics listener panics first, which kills the whole subprocess.
    Callers discover the address through ``url()``, so nothing depends on a fixed number."""

    @staticmethod
    def _free_port(host: str) -> int:
        with socket.socket() as s:
            s.bind((host, 0))
            return s.getsockname()[1]

    def __init__(self, worker_urls, *, policy="cache_aware", balance=(10, 1.2), port=None, max_payload_mb=512):
        import subprocess
        import sys

        self._host = ray.util.get_node_ip_address()
        self._port = port or self._free_port(self._host)
        self._proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vllm_router.launch_router",
                "--host",
                self._host,
                "--port",
                str(self._port),
                "--prometheus-host",
                self._host,
                "--prometheus-port",
                str(self._free_port(self._host)),
                "--policy",
                policy,
                # cache_aware keeps its prefix placement until (max - min) > abs AND max > rel * min.
                # The router's 64 / 1.5 are sized for a serving fleet: one rollout batch puts only
                # `rollout.generate_batch_size` requests in flight across the engines, so a gap above 64
                # is unreachable and one slow engine kept filling until its KV cache thrashed. vime
                # runs the same workload at 10 / 1.2 (vime/backends/vllm_utils/arguments.py).
                "--balance-abs-threshold",
                str(balance[0]),
                "--balance-rel-threshold",
                str(balance[1]),
                "--max-payload-size",
                str(max_payload_mb * 1024 * 1024),  # token-id / embed payloads are large
                "--worker-urls",
                *[str(u) for u in worker_urls],
            ]
        )

    def url(self):
        return f"http://{self._host}:{self._port}"

    def ready(self, timeout_s=180.0):
        """Block until the router port accepts connections (it health-checks its workers first).
        Fail fast if the router subprocess died instead of waiting out the full timeout."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            rc = self._proc.poll()
            if rc is not None:
                raise RuntimeError(f"vLLM router subprocess exited ({rc}) before binding {self._host}:{self._port}")
            with socket.socket() as s:
                s.settimeout(1.0)
                if s.connect_ex((self._host, self._port)) == 0:
                    return self.url()
            time.sleep(2.0)
        raise RuntimeError(f"vLLM router did not come up on {self._host}:{self._port}")


def _decode_routed_experts(blob):
    """R3 routed experts -> ndarray [tokens, moe_layers, topk]. The disagg engine ships a base64 .npy
    (faithful); also accept nested JSON lists for forward-compat."""
    if isinstance(blob, str):
        return np.load(io.BytesIO(base64.b64decode(blob)))
    return np.asarray(blob)


def _inference_sampling_params(sp) -> dict:
    """The ``sampling_params`` object for vLLM's ``/inference/v1/generate`` (vime's shape). Every
    sampling knob is sent explicitly, defaults included, because the server fills an omitted one
    from the checkpoint's generation_config; only min_tokens, seed and the stop lists are sent when set."""
    fields = {
        "max_tokens": sp.max_tokens,
        "logprobs": getattr(sp, "logprobs", None) or 1,
        "temperature": sp.temperature,
        "top_p": sp.top_p,
        "skip_special_tokens": getattr(sp, "skip_special_tokens", True),
    }
    # ALWAYS send top_k: when omitted the server silently falls back to the model's
    # generation_config (Qwen ships top_k=20), diverging sampling from the training
    # config AND renormalizing returned logprobs over the truncated support.
    tk = getattr(sp, "top_k", -1)
    fields["top_k"] = tk if tk not in (0, None) else -1
    if getattr(sp, "min_tokens", 0):
        fields["min_tokens"] = sp.min_tokens
    if getattr(sp, "seed", None) is not None:
        fields["seed"] = sp.seed
    # Penalties and min_p are ALSO sent unconditionally: any field omitted from the
    # request is silently filled from the checkpoint's generation_config, decoupling
    # rollout sampling from the training configuration.
    for name, default in (
        ("repetition_penalty", 1.0),
        ("frequency_penalty", 0.0),
        ("presence_penalty", 0.0),
        ("min_p", 0.0),
    ):
        v = getattr(sp, name, None)
        fields[name] = default if v is None else v
    for name in ("stop", "stop_token_ids"):
        v = getattr(sp, name, None)
        if v:
            fields[name] = list(v)
    # The runner decodes the action text from the ids itself, so skip vLLM's frontend detokenizer
    # (with top-k logprobs it re-decodes every candidate of every token and pins that process at
    # 100% CPU; stop STRINGS are the one thing that needs it). Top-k logprobs go to vLLM's flat
    # per-request storage instead of one dict of Logprob objects per token.
    if "stop" not in fields:
        fields["detokenize"] = False
    if fields["logprobs"] > 1:
        fields["flat_logprobs"] = True
        if "stop" in fields:
            # Under the detokenizer vLLM 0.31.0 names a top_logprobs entry by its text only, so the
            # candidate id is lost; stop_token_ids keep the ids.
            raise ValueError("score centering (top-k logprobs) does not support stop strings; use stop_token_ids")
    return fields


def _image_data_uri(image) -> str:
    """PIL image -> a ``data:`` URI for the render endpoint's ``image_url`` content."""
    buf = io.BytesIO()
    # compress_level=1 (default) or 0 (MOLT_RENDER_PNG_COMPRESS_LEVEL=0, stored-block lossless PNG)
    # are both 100% lossless (bit-identical RGB pixels); level 0 cuts PNG encode/decode CPU 5-10x.
    level = int(os.environ.get("MOLT_RENDER_PNG_COMPRESS_LEVEL", "1") or "1")
    level = max(0, min(9, level))
    image.convert("RGB").save(buf, format="PNG", compress_level=level)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _align_features_to_canonical(
    features: dict, canonical: list, image_token_id, *, max_length_delta: int = 2
) -> None:
    """Point render's mm features at the image-placeholder run(s) in our canonical HF prompt IN PLACE.

    vLLM splices each image's N vision embeds (from ``kwargs_data``) into a contiguous run of
    ``image_token_id`` tokens. We DISCARD render's own ``mm_placeholders`` offsets and take offset+length
    from the canonical runs: for omni3 render over-counts (274, including the IMG_START/END markers) vs the
    272 embeds, and its offset points AT a marker — trusting it splices the wrong count into the wrong
    span (e.g. length 1 -> 1 embed spliced while the actor forwards all 272 -> train/rollout token
    mismatch). The canonical id-``image_token_id`` runs match the embeds by construction (the same HF
    processor built both the prompt and the training pixel_values). One run per image, left to right.

    Validates exact run-count parity (catching stray generated ``image_token_id`` runs that would shift
    all subsequent images), ``kwargs_data``/``mm_hashes`` count parity, and per-image length agreement
    within ``max_length_delta`` (allowing omni3's +2 marker over-count while rejecting real mismatches
    like 64 vs 640 before ``/inference/v1/generate``, degrading to a single dropped rollout instead of
    killing vLLM EngineCore with ``EngineDeadError``)."""
    ph = features.get("mm_placeholders")
    if not isinstance(ph, dict) or not ph.get("image"):
        raise ValueError("render features missing image mm_placeholders")
    if image_token_id is None:
        raise ValueError("image_token_id is required to align mm placeholders to the canonical prompt")
    rendered = ph["image"]
    expected_count = len(rendered)

    runs, pos, n = [], 0, len(canonical)
    while pos < n:
        if canonical[pos] != image_token_id:
            pos += 1
            continue
        start = pos
        pos += 1
        while pos < n and canonical[pos] == image_token_id:
            pos += 1
        runs.append({"offset": start, "length": pos - start})

    if len(runs) != expected_count:
        raise ValueError(
            f"image placeholder run count mismatch: canonical has {len(runs)} runs of token "
            f"{image_token_id}, render returned {expected_count} images"
        )
    for key in ("kwargs_data", "mm_hashes"):
        block = features.get(key)
        if isinstance(block, dict) and isinstance(block.get("image"), list) and len(block["image"]) != expected_count:
            raise ValueError(f"image {key} count mismatch: got {len(block['image'])}, expected {expected_count}")
    for i, (rend, run) in enumerate(zip(rendered, runs)):
        rend_len = rend.get("length") if isinstance(rend, dict) else None
        if isinstance(rend_len, int) and rend_len > 0 and abs(rend_len - run["length"]) > max_length_delta:
            raise ValueError(
                f"image {i} placeholder length mismatch: render={rend_len}, canonical={run['length']} "
                f"(max_delta={max_length_delta})"
            )
    ph["image"] = runs


def _image_items(features: dict, count: int):
    """(kwargs_data items, mm_hashes items, rendered lengths) of an image-only render of ``count`` images, else None."""
    required = {"mm_placeholders", "kwargs_data", "mm_hashes"}
    allowed = required | {"mm_metadata"}
    if not required.issubset(features) or not set(features).issubset(allowed):
        return None
    if any(not isinstance(features[k], dict) or set(features[k]) != {"image"} for k in required):
        return None
    meta = features.get("mm_metadata")
    if meta is not None and (not isinstance(meta, dict) or set(meta) != {"image"}):
        return None
    ph, kwargs, hashes = (
        features["mm_placeholders"]["image"],
        features["kwargs_data"]["image"],
        features["mm_hashes"]["image"],
    )
    if (
        not isinstance(ph, list)
        or not isinstance(kwargs, list)
        or not isinstance(hashes, list)
        or len(ph) != count
        or len(kwargs) != count
        or len(hashes) != count
    ):
        return None
    lengths = [int(p.get("length") or 0) if isinstance(p, dict) else 0 for p in ph]
    return list(kwargs), list(hashes), lengths


class RouterGenerateClient:
    """The unified rollout transport over the router.

    ``generate(token_ids, sp, mm) -> (RequestOutput, off_policy_len)`` is the token-in / token-out
    path for BOTH the StepEnvRunner and the chat server, over vLLM's ``/inference/v1/generate`` (vime's
    transport). It carries token_ids + vLLM-shaped logprobs + R3 routed_experts (base64 npy, unified
    prompt+gen array). VLM: it first ``/v1/chat/completions/render``s the image(s) SERVER-SIDE to get
    vLLM's mm ``features`` (pixel tensors), realigns those placeholders onto our canonical HF prompt
    ids, and sends them with the generate — the image is embedded by STOCK server-side mm processing
    (no vLLM source patch). Both routes are custom, so the vllm-router forwards them VERBATIM (unlike
    the OpenAI ``/v1/*`` routes, whose token_ids the router schema-strips). It also carries the shared
    aiohttp session (``.http``)."""

    # MOLT_RENDER_CACHE=1: per-session render cache. A rollout's image list only grows (the chat server passes the
    # same PIL objects every turn), and render's per-image kwargs_data / mm_hashes depend on that image alone (the
    # image processor's per-image budget is independent of the image count below ~512 images; checked bitwise on
    # the M2 processor), so a turn renders only its new images and reuses the earlier items. mm_placeholders are
    # rebuilt by _align_features_to_canonical anyway. Off by default; the engine-side mm cache stays off.
    RENDER_CACHE_SESSIONS = 64

    def __init__(
        self,
        http_client,
        *,
        model_name="policy",
        image_token_id=None,
        engine_urls=None,
        priority_scheduling: bool = False,
    ):
        self.http = http_client
        self.model_name = model_name
        self.image_token_id = image_token_id  # HF processor's image placeholder id (VLM realign)
        self._engine_urls = [str(u).rstrip("/") for u in engine_urls] if engine_urls else None
        self._render_cache_on = os.environ.get("MOLT_RENDER_CACHE") == "1"
        self._render_cache_sessions = max(
            1, int(os.environ.get("MOLT_RENDER_CACHE_SESSIONS", str(self.RENDER_CACHE_SESSIONS)) or self.RENDER_CACHE_SESSIONS)
        )
        self._render_cache = OrderedDict()  # session id -> (images, kwargs_data items, mm_hashes items), LRU
        self._delta_mm_on = self._render_cache_on and float(os.environ.get("MOLT_VLLM_MM_CACHE_GB", "0") or 0) > 0
        self._sent_mm_hashes = OrderedDict()  # session id -> (target_base, set[mm_hash]), LRU
        self.delta_mm_elided_ct = 0
        self.delta_mm_rehydrate_ct = 0
        # Dynamic vLLM priority scheduling (only emits `priority` in request body when True,
        # since vLLM raises a 400 error if priority != 0 is sent to an FCFS-scheduled engine).
        self._priority_scheduling = bool(priority_scheduling)
        self._group_priorities: dict[str, int] = {}
        self._session_to_group: dict[str, str] = {}

    def invalidate_mm_cache(self) -> None:
        """Clear engine-side sent MM hash tracking (e.g., after an engine restart or cache flush)."""
        self._sent_mm_hashes.clear()

    def register_session_group(self, session_id: str, group_id: Optional[str]) -> None:
        if session_id and group_id:
            self._session_to_group[session_id] = group_id

    def set_group_priority(self, group_id: str, priority: int) -> None:
        if group_id:
            self._group_priorities[group_id] = int(priority)

    def clear_group_priority(self, group_id: str) -> None:
        self._group_priorities.pop(group_id, None)

    def resolve_priority(self, session_id: Optional[str] = None) -> int:
        if not self._priority_scheduling:
            return 0
        from molt.trainer.rollout import router as _router_mod

        gid = (self._session_to_group.get(session_id) if session_id else None) or _router_mod._CURRENT_GROUP_ID.get()
        return self._group_priorities.get(gid, 0) if gid is not None else 0

    def discard_session(self, session_id: str) -> None:
        """Release per-session cached render features, sent hashes, and priority mapping on rollout exit."""
        self._render_cache.pop(session_id, None)
        self._sent_mm_hashes.pop(session_id, None)
        self._session_to_group.pop(session_id, None)

    def _engine_for(self, session_id: str | None) -> str | None:
        if not self._engine_urls:
            return None
        key = (session_id or "").encode("utf-8")
        idx = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % len(self._engine_urls)
        return self._engine_urls[idx]

    def _target_url(self, path: str, session_id: str | None) -> str:
        base = self._engine_for(session_id)
        return f"{base}{path}" if base else path

    def _sent_hashes_for(self, session_id: str, target_base: str) -> set[str]:
        entry = self._sent_mm_hashes.pop(session_id, None)
        if entry is not None and entry[0] == target_base:
            hashes = entry[1]
        else:
            hashes = set()
        self._sent_mm_hashes[session_id] = (target_base, hashes)
        while len(self._sent_mm_hashes) > self._render_cache_sessions:
            self._sent_mm_hashes.popitem(last=False)
        return hashes

    async def generate(self, prompt_token_ids, sampling_params, multi_modal_data=None, session_id=None):
        prompt = list(prompt_token_ids)
        # One ``session_id`` per rollout goes out as ``x-session-id``. The default cache_aware policy
        # ignores headers and places each generate by its token prefix, so a rollout's turns (each
        # extending the last) stay on one engine until load skews; the header is the routing key only
        # under ``--vllm.router_policy consistent_hash``. Falls back to a per-call id when none is passed.
        sid = session_id or uuid4().hex
        features = None
        if multi_modal_data and multi_modal_data.get("image"):
            features = await self._render_features(multi_modal_data["image"], sid)
            _align_features_to_canonical(features, prompt, self.image_token_id)
        return await self._generate_inference(prompt, sampling_params, features, sid)

    async def _post(self, path, payload, session_id, *, max_attempts: int = 20):
        """POST to a router route (``model`` + the routing-affinity header injected), return parsed JSON.

        Tries a transient failure 20 times, a second apart — a 5xx or a refused/dropped connection while
        the router or an engine is still warming up (its port binds before its workers pass health
        checks) or is briefly overloaded — so a hiccup costs a retry, not a dropped rollout (vime/slime
        retry the same way). A 4xx is a real client bug, so it fails fast rather than burn the retry
        budget. The session sets no read timeout, so a slow generation never lands here at all."""
        target = self._target_url(path, session_id)
        headers = {"x-session-id": session_id} if session_id else None
        body = {"model": self.model_name, **payload}
        use_raw = isinstance(self.http, aiohttp.ClientSession) and (
            "features" in payload or len(payload.get("token_ids") or ()) > 4096
        )
        raw_bytes = None
        if use_raw:
            raw_bytes = await asyncio.to_thread(_fast_json_dumps, body)
            headers = {**(headers or {}), "Content-Type": "application/json"}
        for attempt in range(max_attempts):
            try:
                post_kwargs = {"data": raw_bytes, "headers": headers} if raw_bytes is not None else {"json": body, "headers": headers}
                async with self.http.post(target, **post_kwargs) as resp:
                    resp.raise_for_status()
                    return await resp.json()
            except (aiohttp.ClientResponseError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError) as e:
                fatal = isinstance(e, aiohttp.ClientResponseError) and e.status < 500  # 4xx = real bug
                if fatal or attempt == max_attempts - 1:
                    raise
            await asyncio.sleep(1)

    async def _render_features(self, images, session_id):
        """Render's ``features`` for ``images``; with the session cache, only the images past the cached prefix."""
        async def render(batch):
            features = (await self._render(batch, session_id)).get("features")
            if features is None:
                raise RuntimeError("/v1/chat/completions/render returned no features for an image prompt.")
            return features

        if not self._render_cache_on:
            return await render(images)
        images = list(images)
        cached = self._render_cache.pop(session_id, None)
        k = 0
        if cached is not None:
            old = cached[0]
            while k < min(len(old), len(images)) and images[k] is old[k]:
                k += 1
            if k < len(old):  # not an extension of the cached list: render everything again
                k = 0
        if k and k == len(images):
            kwargs, hashes, lengths = cached[1], cached[2], cached[3]
        else:
            new = await render(images[k:])
            items = _image_items(new, len(images) - k)
            if items is None:  # a features shape this cache does not know: no caching for this session
                return new if k == 0 else await render(images)
            kwargs = (cached[1][:k] if k else []) + items[0]
            hashes = (cached[2][:k] if k else []) + items[1]
            lengths = (cached[3][:k] if k else []) + items[2]
            if k == 0:
                self._remember(session_id, images, kwargs, hashes, lengths)
                return new
        self._remember(session_id, images, kwargs, hashes, lengths)
        return {
            "mm_placeholders": {"image": [{"offset": 0, "length": ln} for ln in lengths]},
            "kwargs_data": {"image": list(kwargs)},
            "mm_hashes": {"image": list(hashes)},
        }

    def _remember(self, session_id, images, kwargs, hashes, lengths):
        self._render_cache[session_id] = (images, list(kwargs), list(hashes), list(lengths))
        while len(self._render_cache) > self._render_cache_sessions:
            self._render_cache.popitem(last=False)

    async def _render(self, images, session_id):
        """POST the image(s) to the stock ``/v1/chat/completions/render`` route (server-side chat
        template + mm processing) and return its ``{token_ids, features}``. We use ONLY ``features``
        (vLLM's mm pixel tensors -> N vision embeds); the placeholder ranges are realigned to our
        canonical prompt by the caller. The router forwards this custom route verbatim."""
        if len(images) <= 1:
            urls = [await asyncio.to_thread(_image_data_uri, image) for image in images]
        else:
            urls = list(await asyncio.gather(*(asyncio.to_thread(_image_data_uri, image) for image in images)))
        content = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
        body = {"messages": [{"role": "user", "content": content}]}
        return await self._post("/v1/chat/completions/render", body, session_id)

    async def _generate_inference(self, prompt_token_ids, sampling_params, features, session_id):
        # R3 routed_experts are enabled ENGINE-side (create_vllm_engines(enable_return_routed_experts)
        # <- --train.routing_replay); the engine then returns them on the choice, which we decode below.
        body = {"token_ids": list(prompt_token_ids), "sampling_params": _inference_sampling_params(sampling_params)}
        prio = self.resolve_priority(session_id)
        if prio != 0:
            body["priority"] = prio
        if features is not None:
            body["features"] = features
        if self._delta_mm_on and features is not None and isinstance(features.get("kwargs_data"), dict):
            target_base = self._engine_for(session_id) or ""
            sent = self._sent_hashes_for(session_id, target_base)
            delta_kwargs = {}
            elided = 0
            mm_hashes = features.get("mm_hashes") or {}
            for mod, items in features["kwargs_data"].items():
                hashes = mm_hashes.get(mod) or []
                if isinstance(items, list) and len(items) == len(hashes):
                    out_items = []
                    for h, item in zip(hashes, items):
                        if item is not None and h in sent:
                            out_items.append(None)
                            elided += 1
                        else:
                            out_items.append(item)
                    delta_kwargs[mod] = out_items
                else:
                    delta_kwargs[mod] = items
            if elided > 0:
                delta_features = {k: v for k, v in features.items() if k != "mm_metadata"}
                delta_features["kwargs_data"] = delta_kwargs
                delta_body = {**body, "features": delta_features}
                try:
                    out = await self._post("/inference/v1/generate", delta_body, session_id, max_attempts=1)
                    self.delta_mm_elided_ct += elided
                except aiohttp.ClientResponseError as e:
                    if e.status in (400, 404, 422) or e.status >= 500:
                        # Post-refit or LRU eviction cleared vLLM's P1 mm_receiver_cache:
                        # immediately resend full kwargs_data once to repopulate the engine cache.
                        sent.clear()
                        self.delta_mm_rehydrate_ct += 1
                        out = await self._post("/inference/v1/generate", body, session_id)
                    else:
                        raise
            else:
                out = await self._post("/inference/v1/generate", body, session_id)
            for hashes in mm_hashes.values():
                if isinstance(hashes, list):
                    sent.update(hashes)
        else:
            out = await self._post("/inference/v1/generate", body, session_id)
        c = out["choices"][0]
        ids = list(c.get("token_ids") or [])
        # logprobs=1 -> choice.logprobs.content[i] = {"token": "token_id:<id>", "logprob": ...}; a
        # non-empty completion MUST carry them (silent zero-fill corrupts the IS correction).
        content = (c.get("logprobs") or {}).get("content") or []
        if ids and not content:
            raise RuntimeError("/inference/v1/generate returned no logprobs.content despite logprobs=1.")
        if content and len(content) != len(ids):
            raise RuntimeError(f"logprobs.content count {len(content)} != completion tokens {len(ids)}.")
        if any("logprob" not in item for item in content):
            raise RuntimeError("/inference/v1/generate returned a logprobs.content entry without a logprob field.")
        logprobs = [{t: SimpleNamespace(logprob=float(item["logprob"]))} for t, item in zip(ids, content)]
        # Score centering (sampling_params.logprobs = k > 1): the sampler's top-k per token as two
        # [n, k] arrays, the sampled token leading each row. vLLM >= 0.31.1 names the candidate with
        # a `token_id` field and no `token`, 0.31.0 only the "token_id:<id>" string. vLLM >= 0.33 no longer
        # cuts a row to k: a sampled token outside the top k makes it k + 1 long, so the cut is made here.
        top_logprobs = None
        if (getattr(sampling_params, "logprobs", None) or 1) > 1:
            k = sampling_params.logprobs
            heads = [(item.get("top_logprobs") or [])[:k] for item in content]
            if any(len(h) != k for h in heads):
                raise RuntimeError(f"/inference/v1/generate returned a top_logprobs row without exactly {k} entries.")
            top_logprobs = (
                np.array(
                    [e["token_id"] if "token_id" in e else e["token"].rsplit(":", 1)[-1] for h in heads for e in h],
                    dtype=np.int64,
                ),
                np.array([e["logprob"] for h in heads for e in h], dtype=np.float32),
            )
            top_logprobs = tuple(a.reshape(len(heads), k) for a in top_logprobs)
        fr = c.get("finish_reason")
        finish_reason = fr.get("type") if isinstance(fr, dict) else (fr or "stop")
        # routed_experts is the UNIFIED full-sequence [tokens,layer,topk] npy (prompt+gen); absorb_routing
        # lays it down by absolute position from 0 (base64 npy is faithful, unlike the old JSON lists).
        re_blob = c.get("routed_experts")
        routed_experts = (
            await asyncio.to_thread(_decode_routed_experts, re_blob) if (re_blob is not None and ids) else None
        )
        gen = SimpleNamespace(
            token_ids=ids,
            text="",  # /inference/v1/generate is token-only; the runner decodes text from token_ids
            finish_reason=finish_reason,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            routed_experts=routed_experts,
        )
        # off_policy_len=0: the HTTP transport can't observe a mid-request weight-swap boundary and
        # doesn't need to — each token keeps its generation-time logprob, so per-token IS
        # (models/loss.py) corrects a mixed-weights request and the tis band drops the diverged tokens.
        return SimpleNamespace(outputs=[gen], prompt_routed_experts=None), 0


@ray.remote(num_cpus=1)  # MUST reserve a CPU: with num_cpus=0 the SPREAD strategy can't balance
# placement (every node looks empty), so runners pile onto a few nodes and their desktop-env VMs
# starve/OOM (18204 connection refused). 1 CPU/runner lets Ray spread them evenly across nodes.
class AgentRunnerActor:
    """One rollout driver process: runs the user's agent runner against the router.

    Loads the agent runner + tokenizer, holds one aiohttp session to the router + a
    ``RouterGenerateClient`` over it, and runs N rollouts of a prompt concurrently. Grading
    and VLM image processing run in-process (GIL-bound), so a fleet of these actors
    (``--rollout.num_runners``) parallelizes that work; the trainer round-robins rollouts
    across them (no pool wrapper — just a list + an index)."""

    def __init__(
        self,
        agent_path,
        router_url,
        *,
        model_path=None,
        model_name="policy",
        priority_scheduling: bool = False,
    ):
        import aiohttp

        from molt.agents.base import load_agent_runner  # lazy: router.py is imported by _chat_server
        from molt.utils import get_tokenizer
        from molt.utils.vlm_utils import media_token_ids

        self._runner = load_agent_runner(agent_path)
        self._tokenizer = get_tokenizer(model_path, None) if model_path else None
        # Image/video placeholder ids, cached once — _process_response_into_experience uses them to
        # detect an image dropped by max_len truncation (vit-embed misalignment) and count tokens.
        self._media_ids = media_token_ids(self._tokenizer) if self._tokenizer else set()
        # VLM image placeholder id (from the HF processor) — the transport uses it to align render's
        # mm features onto our canonical prompt's image-token run (see _align_features_to_canonical).
        image_token_id = getattr(self._tokenizer, "image_token_id", None)
        # No timeout at all. /inference/v1/generate is non-streaming, so the engine sends nothing
        # until the turn is fully generated: to the client "still generating" and "wedged" are the
        # same silence, and any finite read timeout eventually kills the former. A slow turn then
        # gets resent and re-runs from token 0, hitting the same wall — the retry can never
        # succeed. slime takes the same position (httpx.Timeout(None) on its rollout client).
        # A crashed engine still surfaces immediately as a connection error, which _post retries.
        # limit=0: don't cap concurrency to the engine fleet at aiohttp's default of 100.
        if isinstance(router_url, (list, tuple)):
            self._http = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None),
                connector=aiohttp.TCPConnector(limit=0),
            )
            self._client = RouterGenerateClient(
                self._http,
                model_name=model_name,
                image_token_id=image_token_id,
                engine_urls=list(router_url),
                priority_scheduling=priority_scheduling,
            )
        else:
            self._http = aiohttp.ClientSession(
                base_url=router_url,
                timeout=aiohttp.ClientTimeout(total=None),
                connector=aiohttp.TCPConnector(limit=0),
            )
            self._client = RouterGenerateClient(
                self._http,
                model_name=model_name,
                image_token_id=image_token_id,
                priority_scheduling=priority_scheduling,
            )
        self._active_group_counts: dict[str, int] = {}

    async def ready(self):
        return True

    async def set_group_priority(self, group_id: str, priority: int) -> None:
        """Update vLLM scheduling priority for in-flight rollouts of `group_id` (lower = higher priority)."""
        self._client.set_group_priority(group_id, priority)

    async def run_group(
        self, prompt, label, images, sampling_params, max_length, n_samples, tools=None, group_id=None
    ):
        """N rollouts of one prompt (unchanged runner) -> per step-sample ``(experience, drop_reason)``.

        The trainer dispatches one rollout per call and passes the prompt's ``group_id`` so the
        rollouts it spreads over several runners still form one group (see _gather_group).

        Each usable trajectory is built into a train-ready Experience HERE, on the producing runner,
        then `offload`ed: its heavy tensors (images / token ids / rollout routing) stay in THIS
        node's object store and only the lazy handle travels to the controller — so a 256-session
        batch of screenshots never concentrates on one node. Tagged group_id (per prompt; GRPO
        baseline) + rollout_id (per rollout; multi-turn step-samples share it). A failed/unusable
        rollout is reported with its drop reason, never raised: training then drops its whole group
        and refills the slot, eval keeps the rest (``SamplesGenerator._filter_group``)."""
        from molt.trainer.rollout import router as _router_mod
        from molt.trainer.rollout.samples_generator import SamplesGenerator

        group_id = group_id or uuid4().hex
        active_counts = getattr(self, "_active_group_counts", None)
        if active_counts is None:
            active_counts = {}
            self._active_group_counts = active_counts
        active_counts[group_id] = active_counts.get(group_id, 0) + 1
        token = _router_mod._CURRENT_GROUP_ID.set(group_id)
        try:
            tasks = [
                self._runner.execute(
                    prompt=prompt,
                    label=label,
                    sampling_params=deepcopy(sampling_params),
                    max_length=max_length,
                    hf_tokenizer=self._tokenizer,
                    llm_engine=self._client,
                    images=images,
                    tools=tools,
                )
                for _ in range(n_samples)
            ]
            gathered = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            _router_mod._CURRENT_GROUP_ID.reset(token)
            remaining = active_counts.get(group_id, 1) - 1
            if remaining <= 0:
                active_counts.pop(group_id, None)
                clear_fn = getattr(getattr(self, "_client", None), "clear_group_priority", None)
                if callable(clear_fn):
                    clear_fn(group_id)
            else:
                active_counts[group_id] = remaining

        results = []
        for r in gathered:  # a failed rollout must not sink the group
            if isinstance(r, BaseException):
                print(f"[runner] dropping failed rollout in group {group_id}: {r!r}", flush=True)
                results.append((None, "runner_error"))
                continue
            rollout_id = uuid4().hex
            for traj in r if isinstance(r, list) else [r]:
                traj.group_id, traj.rollout_id = group_id, rollout_id
                try:
                    exp, drop_reason = SamplesGenerator._process_response_into_experience(
                        traj, self._media_ids, max_length
                    )
                except Exception as e:  # a malformed trajectory must not sink the group either
                    print(f"[runner] dropping unconvertible rollout in group {group_id}: {e!r}", flush=True)
                    exp, drop_reason = None, "convert_error"
                if exp is None:
                    results.append((None, drop_reason))
                    continue
                # Offload the heavy tensors into THIS runner's object store; the controller receives
                # a lazy Experience (a handle) and only its consuming rank calls reload() to fetch them.
                results.append((exp.offload(), None))
        return results


def create_vllm_router(engines, *, policy="cache_aware", balance=(10, 1.2), port=None):
    """Serve each engine's OpenAI API + launch the vllm-router in front; return (router, url).

    Default policy ``cache_aware``: a generate goes to the engine whose radix tree holds its token
    prefix, so a rollout's turns stay together, and to the shortest queue once engines fall out of
    balance. ``consistent_hash`` hashed the per-rollout ``x-session-id`` blind to load, so engines
    filled unevenly and the slow one thrashed its KV cache."""
    engine_urls = ray.get([e.serve_openai.remote() for e in engines])
    if policy == "consistent_hash" and os.environ.get("MOLT_DIRECT_ENGINE_ROUTING", "0") == "1":
        # Bypass the single-node Rust router process: each AgentRunnerActor hashes session_id
        # directly to one engine URL (48x network fan-out, zero proxy hop, 100% cache stickiness).
        return None, list(engine_urls)
    router = VllmRouterActor.remote(engine_urls, policy=policy, balance=balance, port=port)
    return router, ray.get(router.ready.remote())
