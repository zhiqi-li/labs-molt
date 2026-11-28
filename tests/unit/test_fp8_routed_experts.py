# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import types
import unittest
from unittest import mock

from molt.cli.train_rl_ray import _ray_runtime_env_vars
from molt.trainer.vllm.vllm_engine import (
    build_fp8_routed_experts_engine_kwargs,
    resolve_fp8_routed_experts_mode,
)
from molt.trainer.vllm.vllm_worker_wrap import _online_derived_scale_params


class TestFp8RoutedExperts(unittest.TestCase):
    def test_resolve_mode_off(self):
        for raw in (None, "", "off", "OFF", "0", "false", "none", "  off  "):
            with self.subTest(raw=raw):
                self.assertIsNone(resolve_fp8_routed_experts_mode(raw))
                self.assertEqual(build_fp8_routed_experts_engine_kwargs(raw), {})

    def test_build_engine_kwargs_modes(self):
        cases = (
            ("per_block", "fp8_per_block"),
            ("fp8_per_block", "fp8_per_block"),
            ("block", "fp8_per_block"),
            ("1", "fp8_per_block"),
            ("true", "fp8_per_block"),
            ("per_channel", "fp8_per_channel"),
            ("fp8_per_channel", "fp8_per_channel"),
            ("channel", "fp8_per_channel"),
            ("per_tensor", "fp8_per_tensor"),
            ("fp8_per_tensor", "fp8_per_tensor"),
            ("tensor", "fp8_per_tensor"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(resolve_fp8_routed_experts_mode(raw), expected)
                kwargs = build_fp8_routed_experts_engine_kwargs(raw)
                self.assertEqual(
                    kwargs,
                    {
                        "quantization": "online",
                        "quantization_config": {"moe": expected},
                        "kv_cache_dtype": "auto",
                    },
                )
                # Strictly routed-MoE only: no linear quantization, no FP8 KV cache, no prefill CUDA graph overrides.
                self.assertNotIn("linear", kwargs["quantization_config"])
                self.assertNotIn("targets", kwargs["quantization_config"])
                self.assertNotIn("compilation_config", kwargs)

    def test_resolve_mode_rejects_invalid(self):
        for bad in ("fp8", "mxfp8", "int8", "kv_fp8", "all"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "vllm.fp8_routed_experts"):
                    resolve_fp8_routed_experts_mode(bad)

    def test_online_derived_scale_params_matches_parent_weight(self):
        held = {
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight",
            "language_model.model.layers.0.mlp.experts.w13_weight",
            "language_model.model.layers.0.mlp.experts.w13_weight_scale_inv",
            "language_model.model.layers.0.mlp.experts.w2_weight",
            "language_model.model.layers.0.mlp.experts.w2_weight_scale_inv",
            "language_model.model.layers.1.mlp.experts.w13_weight",
            "language_model.model.layers.1.mlp.experts.w13_weight_scale",
            "language_model.model.layers.1.mlp.experts.w2_weight",
            "language_model.model.layers.1.mlp.experts.w2_weight_scale",
        }
        # Layer 0 updated both w13 & w2; Layer 1 updated w13 only (w2 missing!).
        loaded = {
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.layers.0.mlp.shared_expert.gate_proj.weight",
            "language_model.model.layers.0.mlp.experts.w13_weight",
            "language_model.model.layers.0.mlp.experts.w2_weight",
            "language_model.model.layers.1.mlp.experts.w13_weight",
        }

        derived = _online_derived_scale_params(held, loaded)
        self.assertEqual(
            derived,
            {
                "language_model.model.layers.0.mlp.experts.w13_weight_scale_inv",
                "language_model.model.layers.0.mlp.experts.w2_weight_scale_inv",
                "language_model.model.layers.1.mlp.experts.w13_weight_scale",
            },
        )
        missing = sorted(held - (loaded | derived))
        self.assertEqual(
            missing,
            [
                "language_model.model.layers.1.mlp.experts.w2_weight",
                "language_model.model.layers.1.mlp.experts.w2_weight_scale",
            ],
        )

    def test_ray_runtime_env_forwards_fp8_routed_experts(self):
        with mock.patch.dict(os.environ, {"MOLT_VLLM_FP8_ROUTED_EXPERTS": "per_block"}):
            env_vars = _ray_runtime_env_vars()
            self.assertEqual(env_vars["MOLT_VLLM_FP8_ROUTED_EXPERTS"], "per_block")

    def test_train_rl_ray_cli_exposes_fp8_routed_experts_flag(self):
        proc = subprocess.run(
            [sys.executable, "-m", "molt.cli.train_rl_ray", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--vllm.fp8_routed_experts", proc.stdout)
        self.assertIn("per_block", proc.stdout)

    def test_create_vllm_engines_wires_fp8_routed_experts(self):
        import molt.trainer.vllm.vllm_engine as ve

        captured = []

        class _FakeActorHandle:
            class _Ready:
                @staticmethod
                def remote():
                    return True

            ready = _Ready()

        class _FakeActorOptions:
            def remote(self, **kwargs):
                captured.append(kwargs)
                return _FakeActorHandle()

        class _FakeRolloutRayActor:
            @staticmethod
            def options(**_kwargs):
                return _FakeActorOptions()

        class _FakePlacementGroup:
            @staticmethod
            def ready():
                return True

        with (
            mock.patch.object(ve, "_assert_supported_vllm", lambda: None),
            mock.patch.object(
                ve,
                "_async_engine_arg_names",
                lambda: {"model", "quantization", "quantization_config", "kv_cache_dtype"},
            ),
            mock.patch.object(ve, "RolloutRayActor", _FakeRolloutRayActor),
            mock.patch.object(ve, "placement_group", lambda *a, **kw: _FakePlacementGroup()),
            mock.patch.object(ve, "PlacementGroupSchedulingStrategy", lambda **kw: kw),
            mock.patch.object(ve.ray, "get", lambda refs: refs),
            mock.patch.object(ve, "vllm", types.SimpleNamespace(__version__="0.34.0")),
        ):
            # Case 1: off + no env -> no quantization kwargs
            env_without = {k: v for k, v in os.environ.items() if k != "MOLT_VLLM_FP8_ROUTED_EXPERTS"}
            with mock.patch.dict(os.environ, env_without, clear=True):
                captured.clear()
                ve.create_vllm_engines(
                    num_engines=1,
                    tensor_parallel_size=1,
                    pretrain="/fake/model",
                    seed=42,
                    full_determinism=False,
                    enforce_eager=False,
                    max_model_len=4096,
                    fp8_routed_experts="off",
                )
                self.assertNotIn("quantization", captured[0])
                self.assertNotIn("quantization_config", captured[0])

            # Case 2: CLI omitted (None) + env per_block -> falls back to env
            with mock.patch.dict(os.environ, {"MOLT_VLLM_FP8_ROUTED_EXPERTS": "per_block"}):
                captured.clear()
                ve.create_vllm_engines(
                    num_engines=1,
                    tensor_parallel_size=1,
                    pretrain="/fake/model",
                    seed=42,
                    full_determinism=False,
                    enforce_eager=False,
                    max_model_len=4096,
                    fp8_routed_experts=None,
                )
                self.assertEqual(captured[0]["quantization"], "online")
                self.assertEqual(captured[0]["quantization_config"], {"moe": "fp8_per_block"})
                self.assertEqual(captured[0]["kv_cache_dtype"], "auto")

                # Case 3: explicit CLI 'off' overrides env per_block
                captured.clear()
                ve.create_vllm_engines(
                    num_engines=1,
                    tensor_parallel_size=1,
                    pretrain="/fake/model",
                    seed=42,
                    full_determinism=False,
                    enforce_eager=False,
                    max_model_len=4096,
                    fp8_routed_experts="off",
                )
                self.assertNotIn("quantization", captured[0])
                self.assertNotIn("quantization_config", captured[0])

                # Case 4: CLI per_channel overrides env per_block
                captured.clear()
                ve.create_vllm_engines(
                    num_engines=1,
                    tensor_parallel_size=1,
                    pretrain="/fake/model",
                    seed=42,
                    full_determinism=False,
                    enforce_eager=False,
                    max_model_len=4096,
                    fp8_routed_experts="per_channel",
                )
                self.assertEqual(captured[0]["quantization"], "online")
                self.assertEqual(captured[0]["quantization_config"], {"moe": "fp8_per_channel"})
                self.assertEqual(captured[0]["kv_cache_dtype"], "auto")


if __name__ == "__main__":
    unittest.main()
