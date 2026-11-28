# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for VLM packing stray image/video placeholder guard and v2 integration seams."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from molt.models import vlm_packing
from molt.models.base import _CP_SDPA_BACKENDS, _sac_attention_save_ops
from molt.models.b200_attn import attention_save_ops as b200_attention_save_ops
from molt.models.fa3 import attention_save_ops as fa3_attention_save_ops


class _FakeInnerModel:
    """Minimal VLM inner model recording arguments passed to get_rope_index."""

    def __init__(self, *, accept_mm_type: bool = True):
        self.calls: list[dict] = []
        self._accept_mm_type = accept_mm_type
        if accept_mm_type:
            self.get_rope_index = self._get_rope_index_with_mm
        else:
            self.get_rope_index = self._get_rope_index_no_mm

    def _get_rope_index_with_mm(
        self,
        input_ids: torch.Tensor,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        mm_token_type_ids=None,
    ):
        self.calls.append(
            {
                "input_ids": input_ids.clone(),
                "image_grid_thw": None if image_grid_thw is None else image_grid_thw.clone(),
                "video_grid_thw": None if video_grid_thw is None else video_grid_thw.clone(),
                "mm_token_type_ids": None if mm_token_type_ids is None else mm_token_type_ids.clone(),
            }
        )
        seq_len = input_ids.shape[1]
        pos = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).view(1, 1, seq_len).expand(3, 1, seq_len)
        return pos.clone(), None

    def _get_rope_index_no_mm(
        self,
        input_ids: torch.Tensor,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
    ):
        self.calls.append(
            {
                "input_ids": input_ids.clone(),
                "image_grid_thw": None if image_grid_thw is None else image_grid_thw.clone(),
                "video_grid_thw": None if video_grid_thw is None else video_grid_thw.clone(),
                "mm_token_type_ids": None,
            }
        )
        seq_len = input_ids.shape[1]
        pos = torch.arange(seq_len, dtype=torch.long, device=input_ids.device).view(1, 1, seq_len).expand(3, 1, seq_len)
        return pos.clone(), None


def _make_fake_vlm(*, accept_mm_type: bool = True, merge_size: int = 2):
    inner = _FakeInnerModel(accept_mm_type=accept_mm_type)
    cfg = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=merge_size))
    return SimpleNamespace(model=inner, config=cfg), inner


def test_stray_video_token_without_video_grid_thw(caplog):
    """Stray generated video placeholder with no video_grid_thw is masked for mRoPE and logs a warning."""
    model, inner = _make_fake_vlm(accept_mm_type=True)
    IMG_ID, VID_ID, PAD_ID = 151655, 151656, 0
    # Doc 0 has 1 valid image (4 merged tokens: 1*4*4 / 4 = 4) + 1 stray generated video token.
    sequences = torch.tensor([[10, IMG_ID, IMG_ID, IMG_ID, IMG_ID, 20, VID_ID, 30]], dtype=torch.long)
    attention_mask = torch.ones_like(sequences)
    mm_inputs = {"image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long)}

    with caplog.at_level(logging.WARNING, logger=vlm_packing.logger.name):
        packed_ids, rolled_packed, packed_pos, packed_seq_ids, indices, packed_len = vlm_packing.pack_vlm_batch_for_cp(
            model,
            sequences,
            attention_mask,
            mm_inputs,
            image_token_id=IMG_ID,
            video_token_id=VID_ID,
            pad_token_id=PAD_ID,
            align_multiple=1,
        )

    assert packed_len == 8
    # Packed token stream preserves the actual sampled token id for loss/logits alignment.
    assert packed_ids[0, 6].item() == VID_ID
    assert rolled_packed.shape == (1, 8)
    assert packed_pos.shape == (3, 1, 8)
    assert packed_seq_ids.tolist() == [[1, 1, 1, 1, 1, 1, 1, 1]]
    assert indices.tolist() == list(range(8))

    # mRoPE call received masked video token -> PAD_ID, mm_token_type_ids=0 at stray video position,
    # while valid image tokens still received mm_token_type_ids=1 and image_grid_thw.
    assert len(inner.calls) == 1
    call = inner.calls[0]
    assert call["input_ids"][0, 6].item() == PAD_ID
    assert call["video_grid_thw"] is None
    assert call["image_grid_thw"].tolist() == [[1, 4, 4]]
    assert call["mm_token_type_ids"].tolist() == [[0, 1, 1, 1, 1, 0, 0, 0]]
    assert any("stray video token" in rec.message for rec in caplog.records)


def test_stray_image_and_video_tokens_multi_doc_no_grids(caplog):
    """Multi-doc batch with stray image & video tokens and neither grid_thw packs cleanly."""
    model, inner = _make_fake_vlm(accept_mm_type=True)
    IMG_ID, VID_ID, PAD_ID = 151655, 151656, 99
    # Doc 0 (len 4): stray image token; Doc 1 (len 3): stray video token + right padding.
    sequences = torch.tensor(
        [
            [11, IMG_ID, 12, 13],
            [21, VID_ID, 22, PAD_ID],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.long)

    with caplog.at_level(logging.WARNING, logger=vlm_packing.logger.name):
        packed_ids, _, packed_pos, packed_seq_ids, _, packed_len = vlm_packing.pack_vlm_batch_for_cp(
            model,
            sequences,
            attention_mask,
            {},
            image_token_id=IMG_ID,
            video_token_id=VID_ID,
            pad_token_id=PAD_ID,
            align_multiple=4,
        )

    assert packed_len == 7
    assert packed_ids.shape == (1, 8)  # padded to align_multiple=4
    assert packed_pos.shape == (3, 1, 8)
    assert packed_seq_ids.tolist() == [[1, 1, 1, 1, 2, 2, 2, 0]]

    assert len(inner.calls) == 2
    assert inner.calls[0]["input_ids"].tolist() == [[11, PAD_ID, 12, 13]]
    assert inner.calls[0]["mm_token_type_ids"].tolist() == [[0, 0, 0, 0]]
    assert inner.calls[1]["input_ids"].tolist() == [[21, PAD_ID, 22]]
    assert inner.calls[1]["mm_token_type_ids"].tolist() == [[0, 0, 0]]
    assert any("stray image token" in rec.message for rec in caplog.records)
    assert any("stray video token" in rec.message for rec in caplog.records)


def test_real_grid_mismatch_still_raises():
    """When image_grid_thw IS provided, mismatched placeholder counts must still raise ValueError."""
    model, _ = _make_fake_vlm(accept_mm_type=True)
    IMG_ID, VID_ID, PAD_ID = 151655, 151656, 0
    # Grid expects 4 tokens (1*4*4/4) but doc has 5 image tokens -> real corruption must fail fast.
    sequences = torch.tensor([[10, IMG_ID, IMG_ID, IMG_ID, IMG_ID, IMG_ID, 20]], dtype=torch.long)
    attention_mask = torch.ones_like(sequences)
    mm_inputs = {"image_grid_thw": torch.tensor([[1, 4, 4]], dtype=torch.long)}

    with pytest.raises(ValueError, match="does not align with grid_thw"):
        vlm_packing.pack_vlm_batch_for_cp(
            model,
            sequences,
            attention_mask,
            mm_inputs,
            image_token_id=IMG_ID,
            video_token_id=VID_ID,
            pad_token_id=PAD_ID,
            align_multiple=1,
        )


def test_fa3_and_b200_coexistence_in_v2(monkeypatch):
    """Verify SM90 FA3 and SM100 B200 cuDNN backends coexist cleanly in molt-rz-prod-v2."""
    assert set(_CP_SDPA_BACKENDS.keys()) == {"cudnn", "flash", "fa3"}
    assert fa3_attention_save_ops() == b200_attention_save_ops()
    sac_ops = _sac_attention_save_ops()
    assert torch.ops.aten._scaled_dot_product_cudnn_attention.default in sac_ops
    assert torch.ops.aten._scaled_dot_product_flash_attention.default in sac_ops

    from torch.utils.checkpoint import SAC_IGNORED_OPS

    assert torch.ops.profiler._record_function_enter_new.default in SAC_IGNORED_OPS
    assert torch.ops.profiler._record_function_exit._RecordFunction in SAC_IGNORED_OPS

    # Verify ensure_blockdiag_cp_varlen_configured dispatches both fa3 and cudnn cleanly
    fake_configure = MagicMock()
    fake_fa3 = MagicMock()
    fake_cudnn = MagicMock()
    fake_blockdiag_mod = SimpleNamespace(configure_cp_varlen=fake_configure)
    with patch.dict("sys.modules", {"nemo_automodel.components.distributed.blockdiag_cp": fake_blockdiag_mod}):
        with patch("molt.models.fa3.install_blockdiag_fa3", fake_fa3), patch(
            "molt.models.b200_attn.install_blockdiag_cudnn", fake_cudnn
        ):
            monkeypatch.setattr(vlm_packing, "_CP_VARLEN_CONFIGURED", False)
            monkeypatch.setenv("MOLT_BLOCKDIAG_ATTN_BACKEND", "fa3")
            vlm_packing.ensure_blockdiag_cp_varlen_configured()
            fake_fa3.assert_called_once()
            fake_configure.assert_called_with(attn_backend="flash", kv_exchange="allgather")

            monkeypatch.setattr(vlm_packing, "_CP_VARLEN_CONFIGURED", False)
            monkeypatch.setenv("MOLT_BLOCKDIAG_ATTN_BACKEND", "cudnn")
            vlm_packing.ensure_blockdiag_cp_varlen_configured()
            fake_cudnn.assert_called_once()
            assert fake_configure.call_count == 2
