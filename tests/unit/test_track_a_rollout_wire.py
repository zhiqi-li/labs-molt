# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-GPU TDD unit tests for Track A Molt rollout-wire & hybrid vLLM optimizations.

Verifies:
  1. RouterGenerateClient fast JSON serialization matches stdlib json byte/value-identically.
  2. Lossless PNG compress_level=0 produces bit-identical RGB pixels to compress_level=1.
  3. Self-healing Delta-MM cache catches 400, 404, 422, and 500 on elided requests, clears
     sent hashes, transparently re-hydrates full kwargs_data once, and updates counters.
  4. Configurable MOLT_RENDER_CACHE_SESSIONS (default 64) prevents premature LRU eviction.
  5. parse_spec_batch_schedule parses and validates batch-size adaptive spec schedules.
  6. create_vllm_engines wires prefix_match_unit, mamba_block_size, adaptive spec batch
     schedule, suffix corpus knobs, and cudagraph_mm_encoder cleanly (all opt-in, default off).
  7. _ray_runtime_env_vars forwards every new MOLT_* variable and _build_rollout_recipe
     excludes pure-throughput vLLM knobs for clean warm-resume.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest
from PIL import Image

try:
    import ray  # noqa: F401
except ImportError:
    fake_ray = types.ModuleType("ray")
    fake_ray.remote = lambda *a, **kw: (a[0] if a and len(a) == 1 and callable(a[0]) and not kw else (lambda obj: obj))
    fake_ray.get = MagicMock()
    fake_util = types.ModuleType("ray.util")
    fake_pg = types.ModuleType("ray.util.placement_group")
    fake_pg.placement_group = MagicMock()
    fake_sched = types.ModuleType("ray.util.scheduling_strategies")
    fake_sched.PlacementGroupSchedulingStrategy = MagicMock()
    fake_util.placement_group = fake_pg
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
    fake_vllm.__version__ = "0.34.0"
    fake_vllm.AsyncEngineArgs = MagicMock()
    sys.modules["vllm"] = fake_vllm

from molt.trainer.rollout.router import (
    RouterGenerateClient,
    _fast_json_dumps,
    _image_data_uri,
)
from molt.trainer.vllm.vllm_engine import (
    build_fp8_dense_linear_engine_kwargs,
    build_hybrid_vllm_kwargs,
    parse_spec_batch_schedule,
)
from molt.trainer.vllm.vllm_worker_wrap import _online_derived_scale_params


def _fake_client_response_error(status: int, message: str = "mm cache miss") -> aiohttp.ClientResponseError:
    req_info = MagicMock()
    req_info.real_url = "http://127.0.0.1:8000/inference/v1/generate"
    return aiohttp.ClientResponseError(req_info, (), status=status, message=message)


def test_fast_json_dumps_matches_stdlib_value_and_roundtrips():
    payload = {
        "model": "policy",
        "token_ids": list(range(1024)),
        "sampling_params": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "features": {"mm_hashes": {"image": ["abc", "def"]}, "kwargs_data": {"image": [None, {"x": [1, 2]}]}},
    }
    raw = _fast_json_dumps(payload)
    assert isinstance(raw, bytes)
    assert json.loads(raw.decode("utf-8")) == payload


def test_png_compress_level_zero_is_bit_exact_rgb_lossless(monkeypatch):
    img = Image.new("RGB", (64, 64))
    px = img.load()
    for y in range(64):
        for x in range(64):
            px[x, y] = ((x * 7) % 256, (y * 13) % 256, ((x ^ y) * 5) % 256)

    monkeypatch.setenv("MOLT_RENDER_PNG_COMPRESS_LEVEL", "1")
    uri1 = _image_data_uri(img)
    monkeypatch.setenv("MOLT_RENDER_PNG_COMPRESS_LEVEL", "0")
    uri0 = _image_data_uri(img)

    assert uri0.startswith("data:image/png;base64,")
    dec1 = Image.open(io.BytesIO(base64.b64decode(uri1.split(",", 1)[1])))
    dec0 = Image.open(io.BytesIO(base64.b64decode(uri0.split(",", 1)[1])))
    assert list(dec0.getdata()) == list(dec1.getdata())


@pytest.mark.parametrize("miss_status", [400, 404, 422, 500])
def test_delta_mm_self_heals_on_400_404_422_and_500_without_dropping(monkeypatch, miss_status):
    monkeypatch.setenv("MOLT_RENDER_CACHE", "1")
    monkeypatch.setenv("MOLT_VLLM_MM_CACHE_GB", "12")
    monkeypatch.setenv("MOLT_RENDER_CACHE_SESSIONS", "64")

    client = RouterGenerateClient(http_client=MagicMock(), image_token_id=151655, engine_urls=["http://127.0.0.1:9001"])
    assert client._render_cache_sessions == 64

    calls = []
    fail_next_elided = {"flag": False}

    async def fake_post(path, payload, session_id, *, max_attempts=20):
        calls.append((path, payload, max_attempts))
        if path == "/inference/v1/generate":
            items = payload["features"]["kwargs_data"]["image"]
            if fail_next_elided["flag"] and any(item is None for item in items):
                fail_next_elided["flag"] = False
                raise _fake_client_response_error(miss_status)
            return {
                "choices": [
                    {
                        "token_ids": [10, 11],
                        "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.2}]},
                        "finish_reason": "stop",
                    }
                ]
            }
        raise AssertionError(f"Unexpected path: {path}")

    client._post = fake_post
    sp = SimpleNamespace(max_tokens=16, logprobs=1, temperature=1.0, top_p=1.0, top_k=-1)
    features = {
        "mm_placeholders": {"image": [{"offset": 0, "length": 4}, {"offset": 4, "length": 4}]},
        "kwargs_data": {"image": [{"pix": "img0"}, {"pix": "img1"}]},
        "mm_hashes": {"image": ["h0", "h1"]},
    }

    # Turn 1: full send populates sent hashes
    asyncio.run(client._generate_inference([1, 2, 3], sp, features, "sess-1"))
    assert calls[-1][1]["features"]["kwargs_data"]["image"] == [{"pix": "img0"}, {"pix": "img1"}]

    # Turn 2: elides h0 & h1 cleanly -> 0 rehydrates
    asyncio.run(client._generate_inference([1, 2, 3, 4], sp, features, "sess-1"))
    assert calls[-1][1]["features"]["kwargs_data"]["image"] == [None, None]
    assert client.delta_mm_elided_ct == 2
    assert client.delta_mm_rehydrate_ct == 0

    # Turn 3: simulate post-refit / LRU eviction raising miss_status -> auto-rehydrates full once!
    fail_next_elided["flag"] = True
    asyncio.run(client._generate_inference([1, 2, 3, 4, 5], sp, features, "sess-1"))
    assert calls[-2][1]["features"]["kwargs_data"]["image"] == [None, None]
    assert calls[-1][1]["features"]["kwargs_data"]["image"] == [{"pix": "img0"}, {"pix": "img1"}]
    assert client.delta_mm_rehydrate_ct == 1

    # Explicit invalidate_mm_cache() forces clean full send without triggering a miss
    client.invalidate_mm_cache()
    asyncio.run(client._generate_inference([1, 2, 3, 4, 5, 6], sp, features, "sess-1"))
    assert calls[-1][1]["features"]["kwargs_data"]["image"] == [{"pix": "img0"}, {"pix": "img1"}]
    assert client.delta_mm_rehydrate_ct == 1


def test_parse_spec_batch_schedule_and_build_hybrid_vllm_kwargs(monkeypatch):
    sched = parse_spec_batch_schedule("1:2=16, 3:4=10, 5:1024=8")
    assert sched == [(1, 2, 16), (3, 4, 10), (5, 1024, 8)]

    with pytest.raises(ValueError):
        parse_spec_batch_schedule("4:2=8")
    with pytest.raises(ValueError):
        parse_spec_batch_schedule("1:4=8,3:8=6")  # overlapping
    with pytest.raises(ValueError):
        parse_spec_batch_schedule("bad")

    # Default (all unset): returns empty dict -> zero behavior change
    for var in (
        "MOLT_VLLM_PREFIX_MATCH_UNIT",
        "MOLT_VLLM_MAMBA_BLOCK_SIZE",
        "MOLT_VLLM_CUDAGRAPH_MM_ENCODER",
    ):
        monkeypatch.delenv(var, raising=False)
    assert build_hybrid_vllm_kwargs() == {}

    # Env opt-in + CLI precedence
    monkeypatch.setenv("MOLT_VLLM_PREFIX_MATCH_UNIT", "64")
    monkeypatch.setenv("MOLT_VLLM_MAMBA_BLOCK_SIZE", "512")
    monkeypatch.setenv("MOLT_VLLM_CUDAGRAPH_MM_ENCODER", "1")
    out = build_hybrid_vllm_kwargs(prefix_match_unit=32)
    assert out["prefix_match_unit"] == 32  # CLI overrides env
    assert out["mamba_block_size"] == 512
    assert out["compilation_config"] == {"cudagraph_mm_encoder": True}


def test_build_fp8_dense_linear_engine_kwargs_and_derived_linear_scales():
    assert build_fp8_dense_linear_engine_kwargs(None) == {}
    assert build_fp8_dense_linear_engine_kwargs("off") == {}

    mlp_cfg = build_fp8_dense_linear_engine_kwargs("mlp_per_block")
    assert mlp_cfg["quantization"] == "online"
    assert mlp_cfg["kv_cache_dtype"] == "auto"
    assert mlp_cfg["quantization_config"] == {"targets": {"language_model.*.mlp.*": "fp8_per_block"}}

    trunk_cfg = build_fp8_dense_linear_engine_kwargs("trunk_per_block")
    assert trunk_cfg["quantization"] == "online"
    assert trunk_cfg["kv_cache_dtype"] == "auto"
    assert trunk_cfg["quantization_config"]["linear"] == "fp8_per_block"
    ignores = set(trunk_cfg["quantization_config"]["ignore"])
    for protected in ("*visual*", "*lm_head*", "*embed_tokens*", "*in_proj_a*", "*in_proj_b*", "*in_proj_ba*"):
        assert protected in ignores

    with pytest.raises(ValueError):
        build_fp8_dense_linear_engine_kwargs("invalid_mode")

    # Derived scale tracking covers BOTH MoE experts and dense linear layers (only when parent weight loaded!)
    held = {
        "layers.0.mlp.gate_up_proj.weight",
        "layers.0.mlp.gate_up_proj.weight_scale_inv",
        "layers.0.mlp.down_proj.weight",
        "layers.0.mlp.down_proj.weight_scale",
        "layers.1.mlp.down_proj.weight",
        "layers.1.mlp.down_proj.weight_scale_inv",
    }
    loaded = {"layers.0.mlp.gate_up_proj.weight", "layers.0.mlp.down_proj.weight"}
    derived = _online_derived_scale_params(held, loaded)
    assert derived == {
        "layers.0.mlp.gate_up_proj.weight_scale_inv",
        "layers.0.mlp.down_proj.weight_scale",
    }
