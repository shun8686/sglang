"""A5 (arch35) FP8 fused sparse KV device cases (K06 / C03).

These cases exercise the FP8-only production chain on A5: packed DSA KV
records, the quantized LIM / CopySFA operators, ``FP8SparseKVCacheManager``
and the FP8 prefill plan/workspace path.  Every random input is seeded and
every numerical assertion compares against an independent torch reference
built from the packed bytes, not from the operator under test.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.kv_capability import DSA_KV_QUANT_BLOCK_SIZE
from sglang.srt.hardware_backend.npu.memory_pool_npu import pack_dsa_quant_kv_cache
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
    FP8DecodeAdapter,
    FP8SparseKVCacheManager,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_attention import (
    forward_fused_sparse_kv_offload,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_budget import (
    FP8_KV_STORAGE_DTYPE,
    fit_sparse_running_requests,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.prefill_kv_plan import (
    make_fp8_prefill_plan,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.mem_cache.kv_cache_dtype import (
    QUANT_MODE_MXFP4,
    QUANT_MODE_MXFP8,
    QUANT_MODE_TOKEN_FP8,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ascend.sparse_kv_offload.batch_builder import make_extend_batch
from sglang.test.ascend.sparse_kv_offload.fixtures import (
    IndexPool,
    bind_budget,
    cleanup_manager,
    make_budget,
    single_rank_parallel_context,
)
from sglang.test.ascend.sparse_kv_offload.reference_attention import (
    reference_attention,
)
from sglang.test.ascend.sparse_kv_offload.reference_lim import (
    assert_lim_topk_matches_scores,
)
from sglang.test.ascend.sparse_kv_offload.reference_resident_plan import (
    ResidentPlanOracle,
)

PACKED_ROW_BYTES = 656
FP8_TOPK = 2048
FP8_INDEX_HEADS = 32
FP8_INDEX_DIM = 128
FP8_ATTN_RTOL = 0.05
FP8_ATTN_ATOL = 0.05
FP8_ATTN_REL_L2_MAX = 0.1
FP8_ATTN_RMS_MAX = 0.1
FP8_ATTN_MAX_ABS = 0.1


def _require_arch35() -> None:
    if not is_npu_arch35():
        pytest.skip("FP8 fused sparse KV device cases require arch35 (A5)")


def _fp8_index_pool(key: torch.Tensor, *, num_layers: int = 1) -> IndexPool:
    return IndexPool(
        key,
        num_layers=num_layers,
        store_dtype=torch.int8,
        kv_cache_dim=PACKED_ROW_BYTES,
        indexer_quant_mode=QUANT_MODE_TOKEN_FP8,
    )


def _pack_fp8_rows(k: torch.Tensor, k_rope: torch.Tensor) -> torch.Tensor:
    """Pack BF16 latent/rope into opaque int8 FP8 KV records."""
    packed = pack_dsa_quant_kv_cache(
        k,
        k_rope,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quant_block_size=DSA_KV_QUANT_BLOCK_SIZE,
        dtype=torch.float8_e4m3fn,
    )
    return packed.view(FP8_KV_STORAGE_DTYPE).reshape(-1, PACKED_ROW_BYTES)


def _dequantize_packed_rows(packed: torch.Tensor) -> torch.Tensor:
    """Dequantize packed FP8 KV records into FP32 ``[rows, 576]`` payloads.

    Layout: 512 bytes FP8 latent | 128 bytes BF16 rope | 16 bytes FP32 scales
    (one scale per 128-element latent tile).
    """
    rows = packed.reshape(-1, PACKED_ROW_BYTES).to(torch.int8).cpu()
    quantized = rows[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    rope = rows[:, 512:640].contiguous().view(torch.bfloat16).float()
    scales = rows[:, 640:656].contiguous().view(torch.float32).reshape(-1, 4)
    latent = (quantized.reshape(-1, 4, 128) * scales[..., None]).reshape(-1, 512)
    return torch.cat((latent, rope), dim=-1)


def _paged_table(batch: int, pages: int) -> torch.Tensor:
    table = torch.zeros((batch, pages), dtype=torch.int32)
    shifts = (0, pages // 3, pages // 5, pages // 7)
    for row in range(batch):
        shift = shifts[row % len(shifts)]
        table[row] = (torch.arange(pages, dtype=torch.int32) + shift) % pages + row * pages
    return table


def _write_logical_key(
    key_f32: torch.Tensor,
    table_cpu: torch.Tensor,
    row,
    positions,
    k0,
    k1=None,
    *,
    scale=None,
    scale_f32=None,
):
    pos = torch.as_tensor(positions, dtype=torch.long)
    if pos.numel() == 0:
        return
    pages = table_cpu[row, pos // 128].long()
    flat = pages * 128 + pos % 128
    key_view = key_f32.view(-1, 128)
    key_view[flat, 0] = k0
    if k1 is not None:
        key_view[flat, 1] = k1
    if scale is not None:
        assert scale_f32 is not None
        scale_f32.view(-1)[flat] = scale


def _lim_scale_sets(length: int):
    """Return per-row high/alt sets that detect ignored or misapplied scales.

    High tokens use (k0=0, k1=3, key_scale=4) -> score 48 with query scales
    (2, 4); alt tokens use (k0=16, k1=0, key_scale=1) -> score 32.  Ignoring
    query_scale flips the ranking to alt=16 > high=12; ignoring key_scale
    flips it to alt=32 > high=12.  Both sets hold 2048 disjoint visible
    tokens and the high set always includes the current token.
    """
    row0_high = list(range(length - FP8_TOPK, length))
    row0_alt = list(range(FP8_TOPK))
    row1_high = list(range(1, FP8_TOPK)) + [length - 1]
    row1_alt = list(range(FP8_TOPK, 2 * FP8_TOPK))
    return [row0_high, row1_high], [row0_alt, row1_alt]


def _make_scaled_lim_inputs(
    batch: int,
    pages: int,
    length: int,
    context: int,
    table_cpu: torch.Tensor,
    *,
    flip_scales: bool = False,
    device: str = "npu",
):
    """Build FP8 LIM inputs with non-uniform token/head scales and poison.

    The key/query values are exact FP8 E4M3 constants so the independent
    FP32 oracle yields deterministic, widely separated scores while any
    ignored scale factor changes the TopK set.
    """
    high_scale, alt_scale = (0.25, 4.0) if flip_scales else (4.0, 1.0)
    key_f32 = torch.full((batch * pages, 128, 1, 128), -8.0, dtype=torch.float32)
    scale_f32 = torch.ones((batch * pages, 128, 1), dtype=torch.float32)
    highs, alts = _lim_scale_sets(length)
    future = list(range(length, context))
    for row in range(min(batch, len(highs))):
        _write_logical_key(
            key_f32,
            table_cpu,
            row,
            highs[row],
            0.0,
            3.0,
            scale=high_scale,
            scale_f32=scale_f32,
        )
        _write_logical_key(
            key_f32,
            table_cpu,
            row,
            alts[row],
            16.0,
            0.0,
            scale=alt_scale,
            scale_f32=scale_f32,
        )
        # Future positions are poisoned; causal masking must exclude them.
        _write_logical_key(
            key_f32,
            table_cpu,
            row,
            future,
            0.0,
            16.0,
            scale=4.0,
            scale_f32=scale_f32,
        )
    key = key_f32.to(device=device).to(torch.float8_e4m3fn)
    key_scale = scale_f32.to(device=device)

    query_f32 = torch.zeros((batch, FP8_INDEX_HEADS, FP8_INDEX_DIM))
    half = FP8_INDEX_HEADS // 2
    query_f32[:, :half, 0] = 1.0
    query_f32[:, half:, 1] = 1.0
    query = query_f32.to(device=device).to(torch.float8_e4m3fn)
    query_scale = torch.ones((batch, FP8_INDEX_HEADS), dtype=torch.float32)
    query_scale[:, :half] = 2.0
    query_scale[:, half:] = 4.0
    query_scale = query_scale.to(device=device)
    weights = torch.full(
        (batch, FP8_INDEX_HEADS),
        1.0 / half,
        dtype=torch.bfloat16,
        device=device,
    )
    return key, key_scale, query, query_scale, weights, highs, alts


def _expected_fp8_prefill_plan(seq_lens, host_block_table, page_size):
    """Independent CPU reference for make_fp8_prefill_plan."""
    batch = len(seq_lens)
    counts = [(int(length) + page_size - 1) // page_size for length in seq_lens]
    starts = []
    offset = 0
    for count in counts:
        starts.append(offset)
        offset += count
    total_pages = offset
    source, valid = [], []
    for row in range(batch):
        for logical_page in range(counts[row]):
            host_page = int(host_block_table[row, logical_page].item())
            remaining = int(seq_lens[row]) - logical_page * page_size
            for column in range(page_size):
                source.append(host_page * page_size + column)
                valid.append(column < remaining)
    max_pages = max(counts, default=0)
    table = torch.zeros((batch, max(1, max_pages)), dtype=torch.int32)
    for row, count in enumerate(counts):
        for logical_page in range(count):
            table[row, logical_page] = starts[row] + logical_page
    return {
        "total_pages": total_pages,
        "source": torch.tensor(source, dtype=torch.int64),
        "destination": torch.arange(total_pages * page_size, dtype=torch.int64),
        "valid": torch.tensor(valid, dtype=torch.bool),
        "block_table": table,
    }


def _assert_fp8_attention_close(actual: torch.Tensor, expected: torch.Tensor, msg: str):
    actual_f = actual.float()
    expected_f = expected.float()
    diff = (actual_f - expected_f).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    rms = diff.pow(2).mean().sqrt().item() if diff.numel() else 0.0
    rel_l2 = (
        diff.norm() / expected_f.norm().clamp_min(1e-12)
    ).item() if diff.numel() else 0.0
    torch.testing.assert_close(
        actual_f,
        expected_f,
        rtol=FP8_ATTN_RTOL,
        atol=FP8_ATTN_ATOL,
        msg=f"{msg}: max_abs={max_abs:.6f} rms={rms:.6f} rel_l2={rel_l2:.6f}",
    )
    assert max_abs <= FP8_ATTN_MAX_ABS, (
        f"{msg}: max_abs={max_abs:.6f} exceeds {FP8_ATTN_MAX_ABS}"
    )
    assert rms <= FP8_ATTN_RMS_MAX, (
        f"{msg}: rms={rms:.6f} exceeds {FP8_ATTN_RMS_MAX}"
    )
    assert rel_l2 <= FP8_ATTN_REL_L2_MAX, (
        f"{msg}: rel_l2={rel_l2:.6f} exceeds {FP8_ATTN_REL_L2_MAX}"
    )


def _fp8_paged_scores(
    query: torch.Tensor,
    query_scale: torch.Tensor,
    weights: torch.Tensor,
    key: torch.Tensor,
    key_scale: torch.Tensor,
    block_table: torch.Tensor,
    *,
    row: int,
    length: int,
) -> torch.Tensor:
    width = query.shape[0]
    q = query.cpu().float() * query_scale.cpu().float()[..., None]
    w = weights.cpu().float()
    pages = block_table.cpu().long()[row]
    page_count = (length + 127) // 128
    offsets = torch.arange(page_count * 128, dtype=torch.long)
    page_ids = pages[:page_count][offsets // 128]
    token_rows = (page_ids * 128 + offsets % 128)[:length]
    keys = key.cpu().float().reshape(-1, FP8_INDEX_DIM)[token_rows]
    scales = key_scale.cpu().float().reshape(-1)[token_rows]
    keys = keys * scales[:, None]
    if width == 0 or length == 0:
        return torch.full((width, length), -torch.inf)
    dots = torch.einsum("qhd,kd->qhk", q, keys)
    scores = (dots.clamp_min(0) * w.unsqueeze(-1)).sum(dim=1)
    qi = torch.arange(width, dtype=torch.long)[:, None]
    ki = torch.arange(length, dtype=torch.long)[None, :]
    reachable = ki <= (length - width + qi)
    return scores.masked_fill(~reachable, -torch.inf)


def test_fp8_operator_loaders_and_capability():
    _require_arch35()
    torch.npu.set_device(0)
    from sglang.kernels.ops.attention.npu_copy_sfa import (
        load_fp8_copy_sfa_operator,
    )
    from sglang.kernels.ops.attention.npu_lim import load_fp8_lim_operator

    lim = load_fp8_lim_operator()
    copy_sfa = load_fp8_copy_sfa_operator()
    assert callable(lim)
    assert callable(copy_sfa)
    capabilities = torch.ops.npu.a5_copy_sfa_capabilities()
    assert capabilities.get("resident_source_gather") == 1


def test_pack_dsa_quant_kv_cache_layout_and_dequant():
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5100)
    device = "npu"
    tokens = 128
    latent = torch.randn(tokens, 1, 512, dtype=torch.bfloat16, device=device)
    rope = torch.randn(tokens, 1, 64, dtype=torch.bfloat16, device=device)
    packed = pack_dsa_quant_kv_cache(
        latent,
        rope,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quant_block_size=DSA_KV_QUANT_BLOCK_SIZE,
        dtype=torch.float8_e4m3fn,
    )
    assert tuple(packed.shape) == (tokens, PACKED_ROW_BYTES)
    assert packed.dtype == torch.float8_e4m3fn
    assert PACKED_ROW_BYTES == 512 + 64 * 2 + 4 * (512 // 128)

    packed_i8 = packed.view(torch.int8)
    assert packed_i8.dtype == FP8_KV_STORAGE_DTYPE
    rope_bytes = (
        packed_i8[:, 512:640]
        .contiguous()
        .cpu()
        .view(torch.uint8)
        .reshape(tokens, 64, 2)
    )
    expected_rope = rope.cpu().view(tokens, 64).view(torch.uint8).reshape(tokens, 64, 2)
    torch.testing.assert_close(rope_bytes, expected_rope, rtol=0, atol=0)

    scales = (
        packed_i8[:, 640:656].contiguous().cpu().view(torch.float32).reshape(tokens, 4)
    )
    assert torch.isfinite(scales).all()
    assert (scales > 0).all()

    dequant = _dequantize_packed_rows(packed_i8)
    target = torch.cat(
        (latent.cpu().view(tokens, 512), rope.cpu().view(tokens, 64)), dim=-1
    ).float()
    latent_error = (dequant[:, :512] - target[:, :512]).norm() / target[:, :512].norm()
    rope_error = (dequant[:, 512:] - target[:, 512:]).abs().max()
    assert latent_error.item() < 0.1
    assert rope_error.item() == 0.0

    # Per-tile independence: four 128-element tiles carry very different
    # magnitudes, so swapped/misaligned per-tile scales are detectable.
    tile_tokens = 8
    tile_scales = (1.0, 64.0, 0.01, 8.0)
    tile_latent = torch.cat(
        [
            torch.randn(tile_tokens, 1, 128, dtype=torch.bfloat16, device=device)
            * magnitude
            for magnitude in tile_scales
        ],
        dim=-1,
    )
    tile_rope = torch.randn(
        tile_tokens, 1, 64, dtype=torch.bfloat16, device=device
    )
    tile_packed = pack_dsa_quant_kv_cache(
        tile_latent,
        tile_rope,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quant_block_size=DSA_KV_QUANT_BLOCK_SIZE,
        dtype=torch.float8_e4m3fn,
    ).view(torch.int8)
    tile_scale_values = (
        tile_packed[:, 640:656]
        .contiguous()
        .cpu()
        .view(torch.float32)
        .reshape(tile_tokens, 4)
    )
    assert torch.isfinite(tile_scale_values).all()
    assert (tile_scale_values[:, 1] > tile_scale_values[:, 3]).all()
    assert (tile_scale_values[:, 3] > tile_scale_values[:, 0]).all()
    assert (tile_scale_values[:, 0] > tile_scale_values[:, 2]).all()
    tile_dequant = _dequantize_packed_rows(tile_packed)
    tile_target = tile_latent.cpu().view(tile_tokens, 4, 128).float()
    tile_dequant_latent = tile_dequant[:, :512].reshape(tile_tokens, 4, 128)
    for tile in range(4):
        max_err = (
            (tile_dequant_latent[:, tile] - tile_target[:, tile])
            .abs()
            .max(dim=-1)
            .values
        )
        max_mag = tile_target[:, tile].abs().max(dim=-1).values.clamp_min(1e-6)
        assert (max_err / max_mag < 0.15).all()

    # Zero, constant, extreme and tiny inputs stay finite and produce valid
    # scales; rope bytes remain exact for every distribution.
    extreme_tokens = 6
    extreme_latent = torch.zeros(
        extreme_tokens, 1, 512, dtype=torch.bfloat16, device=device
    )
    extreme_latent[1].fill_(1.0)
    extreme_latent[2].fill_(1000.0)
    extreme_latent[2, 0, 0] = 60000.0
    extreme_latent[3].fill_(1e-4)
    extreme_latent[4, 0, :128] = 0.0
    extreme_latent[4, 0, 128:] = 7.0
    extreme_latent[5].fill_(-3.0)
    extreme_rope = torch.randn(
        extreme_tokens, 1, 64, dtype=torch.bfloat16, device=device
    )
    extreme_packed = pack_dsa_quant_kv_cache(
        extreme_latent,
        extreme_rope,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        quant_block_size=DSA_KV_QUANT_BLOCK_SIZE,
        dtype=torch.float8_e4m3fn,
    ).view(torch.int8)
    extreme_scale_values = (
        extreme_packed[:, 640:656]
        .contiguous()
        .cpu()
        .view(torch.float32)
        .reshape(extreme_tokens, 4)
    )
    assert torch.isfinite(extreme_scale_values).all()
    assert (extreme_scale_values >= 0).all()
    assert (extreme_scale_values[1:] > 0).all()
    # Only latent bytes 0..511 are FP8; rope(512..639) and scales(640..655)
    # are BF16/FP32 and must not be interpreted as FP8 lanes.
    assert torch.isfinite(
        extreme_packed[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    ).all()
    extreme_rope_bytes = (
        extreme_packed[:, 512:640]
        .contiguous()
        .cpu()
        .view(torch.uint8)
        .reshape(extreme_tokens, 64, 2)
    )
    expected_extreme_rope = (
        extreme_rope.cpu().view(extreme_tokens, 64).view(torch.uint8).reshape(
            extreme_tokens, 64, 2
        )
    )
    torch.testing.assert_close(
        extreme_rope_bytes, expected_extreme_rope, rtol=0, atol=0
    )
    extreme_dequant = _dequantize_packed_rows(extreme_packed)
    assert torch.isfinite(extreme_dequant).all()
    assert torch.count_nonzero(extreme_dequant[0, :512]) == 0
    constant_err = (
        extreme_dequant[1, :512] - 1.0
    ).abs().max().item()
    assert constant_err < 0.15
    large_rel = (
        (extreme_dequant[2, :512] - extreme_latent[2].cpu().view(512).float()).norm()
        / extreme_latent[2].cpu().view(512).float().norm()
    ).item()
    assert large_rel < 0.1


def test_fp8_lim_adapter_topk_matches_oracle():
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5200)
    device = "npu"
    batch = 3
    capacity = 4096
    length = capacity + 129
    context = ((length + 127) // 128) * 128
    pages = context // 128
    table_cpu = _paged_table(batch, pages)
    key, key_scale, query, query_scale, weights, highs, alts = (
        _make_scaled_lim_inputs(batch, pages, length, context, table_cpu)
    )
    assert not torch.allclose(key_scale.cpu(), torch.ones_like(key_scale.cpu()))
    assert not torch.allclose(query_scale.cpu(), torch.ones_like(query_scale.cpu()))
    assert len(set(highs[0])) == FP8_TOPK and len(set(alts[0])) == FP8_TOPK
    assert not (set(highs[0]) & set(alts[0]))
    table = table_cpu.to(device)

    index_pool = _fp8_index_pool(key, num_layers=1)
    budget = make_budget(
        request_rows=3,
        resident_rows=3,
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=FP8_INDEX_HEADS,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
    )
    bind_budget(budget, index_pool)
    last_prefix = torch.full(
        (budget.resident_rows + 1,), -1, dtype=torch.int32, device=device
    )
    adapter = FP8DecodeAdapter(
        budget, device=device, last_prefix=last_prefix, request_to_resident=None
    )
    slot_pool = torch.full(
        (budget.resident_rows + 1, context), -1, dtype=torch.int32, device=device
    )

    inputs = SimpleNamespace(
        batch_size=batch,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([length, length, 0], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([length, length, 0], dtype=torch.int32),
        positions=torch.tensor([length - 1, length - 1, 0], dtype=torch.int64, device=device),
        out_cache_loc=torch.tensor([length - 1, length - 1, -1], dtype=torch.int32, device=device),
        spec_info=None,
    )
    plan = adapter.select(
        query=query,
        weights=weights,
        key=key,
        block_table=table,
        forward_batch=inputs,
        slot_pool=slot_pool,
        query_scale=query_scale,
        key_scale=key_scale,
    )
    torch.npu.synchronize()
    scores_by_row = {}
    for row in (0, 1):
        scores = _fp8_paged_scores(
            query[row][None],
            query_scale[row][None],
            weights[row][None],
            key,
            key_scale,
            table,
            row=row,
            length=length,
        )
        scores_by_row[row] = scores
        assert_lim_topk_matches_scores(plan.source_ids[row][None], scores)
    with pytest.raises(AssertionError):
        assert_lim_topk_matches_scores(plan.source_ids[0][None], scores_by_row[1])
    original_ids = set(plan.source_ids[0].cpu().tolist())
    assert original_ids == set(highs[0])
    # Discriminative power: ignoring either scale changes the legal TopK set.
    for wrong_query_scale, wrong_key_scale in (
        (torch.ones_like(query_scale), key_scale),
        (query_scale, torch.ones_like(key_scale)),
        (torch.ones_like(query_scale), torch.ones_like(key_scale)),
    ):
        wrong_scores = _fp8_paged_scores(
            query[0][None],
            wrong_query_scale[0][None],
            weights[0][None],
            key,
            wrong_key_scale,
            table,
            row=0,
            length=length,
        )
        with pytest.raises(AssertionError):
            assert_lim_topk_matches_scores(
                plan.source_ids[0][None], wrong_scores
            )
    assert not bool(plan.valid_rows[2].cpu())
    assert not bool(plan.sparse_rows[2].cpu())
    assert adapter._pre_states[:2].cpu().tolist() == [-2, -2]
    assert plan.miss_counts[:2].cpu().tolist() == [capacity, capacity]
    assert adapter._pre_cache_sizes[:2].cpu().tolist() == [capacity, capacity]

    # A second call with flipped token-wise scales must select the alt set;
    # no scale or metadata result may be reused from the first call.
    flipped_key, flipped_key_scale, flipped_query, flipped_query_scale, (
        flipped_weights
    ), _, _ = _make_scaled_lim_inputs(
        batch, pages, length, context, table_cpu, flip_scales=True
    )
    flipped_plan = adapter.select(
        query=flipped_query,
        weights=flipped_weights,
        key=flipped_key,
        block_table=table,
        forward_batch=inputs,
        slot_pool=torch.full_like(slot_pool, -1),
        query_scale=flipped_query_scale,
        key_scale=flipped_key_scale,
    )
    torch.npu.synchronize()
    flipped_scores = _fp8_paged_scores(
        flipped_query[0][None],
        flipped_query_scale[0][None],
        flipped_weights[0][None],
        flipped_key,
        flipped_key_scale,
        table,
        row=0,
        length=length,
    )
    assert_lim_topk_matches_scores(flipped_plan.source_ids[0][None], flipped_scores)
    flipped_ids = set(flipped_plan.source_ids[0].cpu().tolist())
    assert flipped_ids == set(alts[0])
    assert flipped_ids != original_ids

    # Below the resident capacity the same adapter takes the dense state.
    dense_length = 100
    dense_inputs = SimpleNamespace(
        batch_size=batch,
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=torch.tensor([1, 2, 0], dtype=torch.int32, device=device),
        seq_lens=torch.tensor(
            [dense_length, dense_length, 0], dtype=torch.int32, device=device
        ),
        seq_lens_cpu=torch.tensor([dense_length, dense_length, 0], dtype=torch.int32),
        positions=torch.tensor(
            [dense_length - 1, dense_length - 1, 0], dtype=torch.int64, device=device
        ),
        out_cache_loc=torch.tensor(
            [dense_length - 1, dense_length - 1, -1], dtype=torch.int32, device=device
        ),
        spec_info=None,
    )
    dense_plan = adapter.select(
        query=query,
        weights=weights,
        key=key,
        block_table=table,
        forward_batch=dense_inputs,
        slot_pool=torch.full_like(slot_pool, -1),
        query_scale=query_scale,
        key_scale=key_scale,
    )
    torch.npu.synchronize()
    assert adapter._pre_states[:2].cpu().tolist() == [-3, -3]
    assert dense_plan.miss_counts[:2].cpu().tolist() == [0, 0]
    assert adapter._pre_cache_sizes[:2].cpu().tolist() == [0, 0]
    assert bool(dense_plan.valid_rows[0].cpu())
    assert bool(dense_plan.valid_rows[1].cpu())
    assert not bool(dense_plan.valid_rows[2].cpu())


def _selected_sets_fp8(length, query_width, capacity, *, warm):
    routes = []
    for route in range(query_width):
        current = list(range(length - query_width, length - query_width + route + 1))
        low_count = FP8_TOPK - len(current)
        low = list(range(low_count))
        if not warm:
            routes.append(low + current)
            continue
        hits = low[2:] + current
        miss_base = capacity + 16
        misses = [miss_base + route, miss_base + 8 + route]
        routes.append(hits + misses)
    return routes


def _build_lim_plan(adapter, oracle_plan, *, batch, query_width, top_k):
    rows = batch * query_width
    src = torch.full((rows, top_k), -1, dtype=torch.int32)
    slots = torch.full((rows, top_k), -1, dtype=torch.int32)
    misses = torch.zeros(rows, dtype=torch.int32)
    for row in range(batch):
        for route in range(query_width):
            idx = row * query_width + route
            src[idx] = torch.tensor(oracle_plan.source_ids[route], dtype=torch.int32)
            slots[idx] = torch.tensor(
                oracle_plan.device_slots[route], dtype=torch.int32
            )
            misses[idx] = oracle_plan.topk_misses[route]
    miss_sources = torch.full((batch, 32768), -1, dtype=torch.int32)
    miss_slots = torch.full_like(miss_sources, -1)
    count = len(oracle_plan.miss_sources)
    if count:
        miss_sources[:, :count] = torch.tensor(
            oracle_plan.miss_sources, dtype=torch.int32
        )
        miss_slots[:, :count] = torch.tensor(oracle_plan.miss_slots, dtype=torch.int32)
    return SimpleNamespace(
        source_ids=src.to("npu"),
        device_slots=slots.to("npu"),
        topk_misses=misses.to("npu"),
        miss_sources=miss_sources.to("npu"),
        miss_slots=miss_slots.to("npu"),
        miss_counts=torch.tensor(
            [oracle_plan.miss_counts] * batch, dtype=torch.int32, device="npu"
        ),
        sparse_rows=torch.ones(batch, dtype=torch.bool, device="npu"),
        valid_rows=torch.ones(batch, dtype=torch.bool, device="npu"),
        request_safe_slots=adapter.request_safe_slots[:batch].clone(),
        resident_safe_slots=adapter.resident_safe_slots[:batch].clone(),
        query_width=query_width,
    )


def test_fp8_copy_sfa_manager_numeric():
    """K06: FP8 packed CopySFA hit/miss/refresh numerics with a manual LIM plan."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5300)
    device = "npu"
    capacity = 4096
    query_width = 1
    batch = 2
    heads = 8
    length = capacity + 129
    context = ((length + 127) // 128) * 128
    pages = context // 128
    key = torch.zeros((batch * pages, 128, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    table = torch.zeros((batch, pages), dtype=torch.int32, device=device)
    for row in range(batch):
        table[row] = torch.arange(pages, dtype=torch.int32, device=device) + row * pages
    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(batch * context, dtype=torch.int64).view(batch, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = _fp8_index_pool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        resident_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=heads,
        max_query_width=query_width,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FP8SparseKVCacheManager(pool, FP8_TOPK, index_k_pool=index_pool)
            host_tokens = manager.host_token_capacity
            assert host_tokens >= batch * context
            generator = torch.Generator().manual_seed(5301)
            latent = torch.randn(
                host_tokens, 1, 512, generator=generator
            ).to(device=device, dtype=torch.bfloat16)
            rope = torch.randn(host_tokens, 1, 64, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            packed = _pack_fp8_rows(latent, rope)
            expected_packed = packed.cpu()
            expected_payload = _dequantize_packed_rows(expected_packed)
            host = manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES)
            host.copy_(packed.view_as(host))

            base_len = length - query_width
            positions = []
            physical = []
            for row in range(batch):
                positions.extend(range(base_len, base_len + query_width))
                physical.extend(mapping[row, base_len : base_len + query_width].tolist())
            inputs = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.DECODE
                if query_width == 1
                else ForwardMode.TARGET_VERIFY,
                req_pool_indices=torch.tensor([1, 2], dtype=torch.int32, device=device),
                seq_lens=torch.tensor([length] * batch, dtype=torch.int32, device=device),
                seq_lens_cpu=torch.tensor([length] * batch, dtype=torch.int32),
                positions=torch.tensor(positions, dtype=torch.int64, device=device),
                out_cache_loc=torch.tensor(physical, dtype=torch.int64, device=device),
                spec_info=None,
            )
            token_rows = batch * query_width
            attn_q = torch.randn(
                token_rows, heads, 512, dtype=torch.bfloat16, device=device
            )
            attn_rope = torch.randn(
                token_rows, heads, 64, dtype=torch.bfloat16, device=device
            )
            fresh = torch.randn(token_rows, 1, 576, dtype=torch.bfloat16, device=device)
            layer = SimpleNamespace(
                layer_id=0,
                tp_k_head_num=1,
                tp_q_head_num=heads,
                scaling=576**-0.5,
            )
            backend = SimpleNamespace(
                graph_mode=False,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )
            adapter = manager.lim_adapter
            oracle = ResidentPlanOracle(batch, context, capacity)

            previous_fresh_packed = None
            expected_miss_counts = {
                "cold": capacity,
                "warm": 3 * query_width,
                "refresh": query_width,
            }
            for pass_name in ("cold", "warm", "refresh"):
                adapter._prepare_forward(table, inputs, query_width)
                selected = _selected_sets_fp8(
                    length, query_width, capacity, warm=pass_name != "cold"
                )
                oracle_plan = oracle.apply(
                    0, selected, length=length, cold=pass_name == "cold"
                )
                plan = _build_lim_plan(
                    adapter,
                    oracle_plan,
                    batch=batch,
                    query_width=query_width,
                    top_k=FP8_TOPK,
                )
                manager.prepare_copy_sfa_plan(plan)
                backend.forward_metadata.sparse_kv_lim_plan = plan
                assert (
                    adapter.actual_seq_lengths_kv[:batch].cpu().tolist()
                    == [capacity + query_width - 1] * batch
                )
                hbm_pages = capacity // 128
                hbm = manager.planner_hbm_block_table[:batch].cpu().long()
                resident_rows = plan.resident_safe_slots.cpu().long().tolist()
                expected_hbm = torch.stack(
                    [
                        torch.arange(hbm_pages, dtype=torch.long) + slot * hbm_pages
                        for slot in resident_rows
                    ]
                )
                torch.testing.assert_close(hbm, expected_hbm, rtol=0, atol=0)

                if pass_name != "cold":
                    fresh.copy_(
                        torch.randn(fresh.shape, generator=generator).to(
                            device=device, dtype=torch.bfloat16
                        )
                    )
                    # Poison every host row, then rewrite only miss rows; hits
                    # must come from the resident packed buffer.
                    host.fill_(-5)
                    miss_count = len(oracle_plan.miss_sources)
                    for row in range(batch):
                        miss_vals = torch.randn(
                            miss_count, 1, 576, generator=generator
                        ).to(device=device, dtype=torch.bfloat16)
                        miss_packed = _pack_fp8_rows(
                            miss_vals[..., :512].contiguous(),
                            miss_vals[..., 512:].contiguous(),
                        )
                        miss_payload = _dequantize_packed_rows(miss_packed)
                        for idx, source in enumerate(oracle_plan.miss_sources):
                            phys = row * context + source
                            host[phys].copy_(miss_packed[idx])
                            expected_packed[phys] = miss_packed[idx].cpu()
                            expected_payload[phys] = miss_payload[idx]

                output = forward_fused_sparse_kv_offload(
                    backend,
                    attn_q,
                    fresh[..., :512].contiguous(),
                    None,
                    layer,
                    inputs,
                    q_rope=attn_rope,
                    k_rope=fresh[..., 512:].contiguous(),
                    topk_indices=plan.source_ids,
                ).clone()
                torch.npu.synchronize()

                fresh_packed = _pack_fp8_rows(
                    fresh[..., :512].contiguous(),
                    fresh[..., 512:].contiguous(),
                )
                fresh_payload = _dequantize_packed_rows(fresh_packed)
                old_fresh_packed = previous_fresh_packed
                if old_fresh_packed is not None:
                    assert not torch.equal(fresh_packed.cpu(), old_fresh_packed)
                previous_fresh_packed = fresh_packed.cpu()
                loc_cpu = inputs.out_cache_loc.cpu().tolist()
                for idx in range(token_rows):
                    phys = int(loc_cpu[idx])
                    expected_packed[phys] = fresh_packed[idx].cpu()
                    expected_payload[phys] = fresh_payload[idx]

                resident = manager.resident_pool.device_k_buffer[0].view(
                    -1, PACKED_ROW_BYTES
                )
                entries = []
                if pass_name == "cold":
                    for idx, source in enumerate(oracle_plan.miss_sources):
                        entries.append((oracle_plan.miss_slots[idx], source))
                else:
                    for idx, source in enumerate(oracle_plan.miss_sources):
                        entries.append((oracle_plan.miss_slots[idx], source))
                    top_k = len(oracle_plan.source_ids[0])
                    miss_prefix = oracle_plan.topk_misses[0]
                    candidates = list(range(miss_prefix, min(top_k, miss_prefix + 8)))
                    candidates.extend(range(miss_prefix, top_k, 256))
                    candidates.extend(range(max(miss_prefix, top_k - 8), top_k))
                    for idx in sorted(set(candidates)):
                        source = oracle_plan.source_ids[0][idx]
                        if source >= 0:
                            entries.append(
                                (oracle_plan.device_slots[0][idx], source)
                            )
                for row in range(batch):
                    slot_idx = torch.tensor(
                        [resident_rows[row] * capacity + slot for slot, _ in entries],
                        dtype=torch.long,
                        device=device,
                    )
                    phys_idx = torch.tensor(
                        [row * context + source for _, source in entries],
                        dtype=torch.long,
                    )
                    torch.testing.assert_close(
                        resident[slot_idx].cpu(),
                        expected_packed[phys_idx],
                        rtol=0,
                        atol=0,
                    )
                if pass_name != "cold":
                    current_source = length - 1
                    current_idx = oracle_plan.miss_sources.index(current_source)
                    current_slot = oracle_plan.miss_slots[current_idx]
                    for row in range(batch):
                        flat_slot = resident_rows[row] * capacity + current_slot
                        torch.testing.assert_close(
                            resident[flat_slot].cpu(),
                            fresh_packed[row].cpu(),
                            rtol=0,
                            atol=0,
                        )
                        assert not torch.equal(
                            resident[flat_slot].cpu(),
                            old_fresh_packed[row],
                        )

                actual = output.cpu().float().view(token_rows, heads, 512)
                ids = plan.source_ids.cpu().long()
                for idx in range(token_rows):
                    row = idx // query_width
                    col = idx % query_width
                    visible = length - query_width + col + 1
                    row_ids = ids[idx]
                    row_ids = row_ids[row_ids >= 0]
                    assert torch.all(row_ids < visible)
                    payload = expected_payload[
                        row * context : row * context + visible
                    ]
                    expected = reference_attention(
                        attn_q[idx].cpu(),
                        attn_rope[idx].cpu(),
                        payload,
                        row_ids,
                        layer.scaling,
                    )
                    _assert_fp8_attention_close(
                        actual[idx], expected, f"{pass_name} row={row} col={col}"
                    )
                with pytest.raises(AssertionError):
                    _assert_fp8_attention_close(
                        actual[0],
                        expected + FP8_ATTN_ATOL * 4,
                        "error-injection",
                    )
                assert oracle_plan.miss_counts == expected_miss_counts[pass_name]
                assert plan.miss_counts.cpu().tolist() == [
                    oracle_plan.miss_counts
                ] * batch
    finally:
        cleanup_manager(manager)


def test_fp8_budget_and_bind_index_k_pool():
    _require_arch35()
    torch.npu.set_device(0)
    device = "npu"
    context = 4096
    pages = context // 128
    key = torch.zeros((pages, 128, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    index_pool = _fp8_index_pool(key, num_layers=2)
    base = {
        "request_rows": 4,
        "resident_rows": 4,
        "context_len": context,
        "cache_tokens": 4096,
        "num_layers": 2,
        "top_k": FP8_TOPK,
        "copy_sfa_query_heads": 8,
        "max_query_width": 1,
        "kv_dtype": torch.float8_e4m3fn,
        "kv_bytes_per_token": PACKED_ROW_BYTES,
        "prefill_workspace_tokens": 512,
    }
    budget = make_budget(**base)
    assert budget.uses_fp8_kv
    assert budget.kv_bytes_per_token == PACKED_ROW_BYTES
    assert "device_k_buffer" in budget.resident_buffers
    assert "device_v_buffer" not in budget.resident_buffers
    spec = budget.resident_buffers["device_k_buffer"]
    assert tuple(spec.shape) == (4, 4096, 1, PACKED_ROW_BYTES)
    assert spec.dtype == FP8_KV_STORAGE_DTYPE
    assert spec.count == 2
    packed_spec = budget.manager_buffers["prefill_packed"]
    assert tuple(packed_spec.shape) == (4, 128, 1, PACKED_ROW_BYTES)
    assert packed_spec.dtype == FP8_KV_STORAGE_DTYPE

    bind_budget(budget, index_pool)
    assert budget.host_token_capacity == pages * 128
    assert budget.host_kv_spec.nbytes == pages * 128 * PACKED_ROW_BYTES * 2
    assert budget.host_kv_bytes == budget.host_kv_spec.nbytes
    assert budget.full_context_bytes_per_request(128) == (
        budget.cache_tokens * budget.num_layers * budget.kv_bytes_per_token
        + budget.context_len * 128
        + budget.context_len * budget.num_layers * 4
    )
    without_workspace = budget.without_prefill_workspace()
    assert without_workspace.prefill_workspace_tokens == 0
    assert "prefill_packed" not in without_workspace.manager_buffers
    assert budget.managed_hbm_bytes - without_workspace.managed_hbm_bytes == (
        packed_spec.nbytes
    )
    budget.validate_batch_size(budget.resident_rows, "eager")
    with pytest.raises(ValueError, match="exceeds.*resident_rows"):
        budget.validate_batch_size(budget.resident_rows + 1, "graph")

    default_budget = make_budget(
        **{**base, "cache_tokens": 0, "prefill_workspace_tokens": 0}
    )
    assert default_budget.cache_tokens == FP8_TOPK
    wide_budget = make_budget(**{**base, "cache_tokens": 0, "max_query_width": 2})
    assert wide_budget.cache_tokens == 2 * FP8_TOPK
    for width in (0, 15):
        with pytest.raises(ValueError, match="query"):
            make_budget(**{**base, "max_query_width": width})

    compact = make_budget(**{**base, "request_rows": 4, "resident_rows": 2})
    assert compact.resident_buffers["device_k_buffer"].shape[0] == 2
    assert compact.resident_buffers["device_slot_map"].shape[0] == 3
    assert tuple(compact.resident_buffers["request_to_resident"].shape) == (4,)
    assert compact.resident_buffers["request_to_resident"].dtype == torch.int32

    available = 1 << 30
    request_bytes = (
        4096 * 2 * PACKED_ROW_BYTES + context * 128 + context * 2 * 4
    )
    fixed_slot_map_bytes = 2 * context * 2 * 4
    rows = fit_sparse_running_requests(
        available,
        max_total_tokens=None,
        cache_tokens=4096,
        context_len=context,
        num_layers=2,
        kv_bytes_per_token=PACKED_ROW_BYTES,
        index_k_and_draft_bytes_per_token=128,
    )
    assert rows == (available - fixed_slot_map_bytes) // request_bytes
    capped = fit_sparse_running_requests(
        available,
        max_total_tokens=3 * context,
        cache_tokens=4096,
        context_len=context,
        num_layers=2,
        kv_bytes_per_token=PACKED_ROW_BYTES,
        index_k_and_draft_bytes_per_token=128,
    )
    assert capped == 3
    with pytest.raises(RuntimeError, match="Cannot fit one sparse KV resident row"):
        fit_sparse_running_requests(
            1,
            max_total_tokens=None,
            cache_tokens=4096,
            context_len=context,
            num_layers=2,
            kv_bytes_per_token=PACKED_ROW_BYTES,
            index_k_and_draft_bytes_per_token=128,
        )

    for overrides in (
        {"top_k": 1024},
        {"copy_sfa_query_heads": 4},
        {"context_len": 262144 + 128},
    ):
        with pytest.raises(ValueError, match="Invalid FP8 KV geometry on arch35."):
            make_budget(**{**base, **overrides})

    # Bind validation: packed width, quantized recipe and key layout.
    fresh_budget = make_budget(**base)
    index_pool.kv_cache_dim = 1152
    with pytest.raises(
        ValueError, match="Packed FP8 KV row width does not match the budget plan."
    ):
        bind_budget(fresh_budget, index_pool)
    index_pool.kv_cache_dim = PACKED_ROW_BYTES

    for mode in (QUANT_MODE_MXFP8, QUANT_MODE_MXFP4):
        index_pool.indexer_quant_mode = mode
        with pytest.raises(
            ValueError, match="supports only the token-wise indexer recipe"
        ):
            bind_budget(fresh_budget, index_pool)
    index_pool.indexer_quant_mode = QUANT_MODE_TOKEN_FP8

    index_pool.indexer_layer_ids = []
    try:
        with pytest.raises(ValueError, match="at least one indexer K layer"):
            bind_budget(fresh_budget, index_pool)
    finally:
        del index_pool.indexer_layer_ids

    bf16_index_pool = IndexPool(
        torch.zeros((pages, 128, 1, 128), dtype=torch.bfloat16, device=device),
        num_layers=2,
        store_dtype=torch.int8,
        kv_cache_dim=PACKED_ROW_BYTES,
        indexer_quant_mode=QUANT_MODE_TOKEN_FP8,
    )
    with pytest.raises(
        ValueError, match="Indexer K pool layout does not match the model budget plan."
    ):
        bind_budget(fresh_budget, bf16_index_pool)
    short_index_pool = _fp8_index_pool(
        torch.zeros((pages, 64, 1, 128), dtype=torch.float8_e4m3fn, device=device),
        num_layers=2,
    )
    with pytest.raises(
        ValueError, match="Indexer K pool layout does not match the model budget plan."
    ):
        bind_budget(fresh_budget, short_index_pool)


def test_fp8_manager_construction_layout():
    _require_arch35()
    torch.npu.set_device(0)
    device = "npu"
    context, capacity, layers, heads = 4352, 4096, 2, 8
    key = torch.zeros(
        (2 * context // 128, 128, 1, 128),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    pool = ReqToTokenPool(2, context, device, False)
    index_pool = _fp8_index_pool(key, num_layers=layers)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=layers,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=heads,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
        prefill_workspace_tokens=512,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FP8SparseKVCacheManager(pool, FP8_TOPK, index_k_pool=index_pool)
        assert isinstance(manager.lim_adapter, FP8DecodeAdapter)
        assert manager.uses_fp8_kv is True
        assert not hasattr(manager, "device_v_buffer")
        assert not hasattr(manager.resident_pool, "device_v_buffer")
        assert len(manager.resident_pool.device_k_buffer) == layers
        for buffer in manager.resident_pool.device_k_buffer:
            assert tuple(buffer.shape) == (
                budget.resident_rows,
                capacity,
                1,
                PACKED_ROW_BYTES,
            )
            assert buffer.dtype == FP8_KV_STORAGE_DTYPE
        assert len(manager.host_kv_buffer) == layers
        alignment = 2 * 1024 * 1024
        for buffer in manager.host_kv_buffer:
            assert buffer.dtype == FP8_KV_STORAGE_DTYPE
            assert buffer.data_ptr() % alignment == 0
        assert tuple(manager.planner_hbm_block_table.shape) == (
            budget.resident_rows,
            capacity // 128,
        )
        assert manager.prefill_packed is not None
        assert tuple(manager.prefill_packed.shape) == (
            4,
            128,
            1,
            PACKED_ROW_BYTES,
        )
        allocations = [
            tensor
            for owner, names in (
                (
                    manager.resident_pool,
                    ("device_k_buffer", "device_slot_map", "last_prefix"),
                ),
                (manager, ("prefill_packed",)),
                (manager.lim_adapter, budget.adapter_buffers),
            )
            for value in (getattr(owner, name) for name in names)
            for tensor in (value if isinstance(value, (list, tuple)) else [value])
            if tensor is not None
        ]
        assert (
            sum(t.numel() * t.element_size() for t in allocations)
            == budget.managed_hbm_bytes
        )
    finally:
        cleanup_manager(manager)


def run_fp8_manager_decode(*, graph: bool):
    """C03: FP8 decode through real LIM + CopySFA, eager and NPUGraph."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5400 + int(graph))
    device = "npu"
    batch = 2
    heads = 8
    capacity = 4096
    length = capacity + 129
    context = ((length + 127) // 128) * 128
    pages = context // 128
    layers = 2
    table_cpu = _paged_table(batch, pages)
    key, key_scale, idx_query, idx_query_scale, idx_weights, _, _ = (
        _make_scaled_lim_inputs(batch, pages, length, context, table_cpu)
    )
    table = table_cpu.to(device)

    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(batch * context, dtype=torch.int64).view(batch, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = _fp8_index_pool(key, num_layers=layers)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=layers,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=heads,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FP8SparseKVCacheManager(pool, FP8_TOPK, index_k_pool=index_pool)
            generator = torch.Generator().manual_seed(5401 + int(graph))
            expected_packed_layers = []
            expected_payload_layers = []
            for layer_id in range(layers):
                latent = torch.randn(
                    batch * context, 1, 512, generator=generator
                ).to(device=device, dtype=torch.bfloat16)
                rope = torch.randn(batch * context, 1, 64, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                packed = _pack_fp8_rows(latent, rope)
                manager.host_kv_buffer[layer_id].view(-1, PACKED_ROW_BYTES).copy_(
                    packed
                )
                packed_cpu = packed.cpu()
                expected_packed_layers.append(packed_cpu.clone())
                expected_payload_layers.append(_dequantize_packed_rows(packed_cpu))

            inputs = SimpleNamespace(
                batch_size=batch,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([1, 2], dtype=torch.int32, device=device),
                seq_lens=torch.empty(batch, dtype=torch.int32, device=device),
                seq_lens_cpu=torch.empty(batch, dtype=torch.int32),
                positions=torch.empty(batch, dtype=torch.int64, device=device),
                out_cache_loc=torch.empty(batch, dtype=torch.int64, device=device),
                spec_info=None,
            )
            attn_q = torch.randn(batch, heads, 512, dtype=torch.bfloat16, device=device)
            attn_rope = torch.randn(batch, heads, 64, dtype=torch.bfloat16, device=device)
            fresh = [
                torch.randn(batch, 1, 576, dtype=torch.bfloat16, device=device)
                for _ in range(layers)
            ]
            fresh_generator = torch.Generator().manual_seed(5402 + int(graph))
            layers_meta = [
                SimpleNamespace(
                    layer_id=i,
                    tp_k_head_num=1,
                    tp_q_head_num=heads,
                    scaling=576**-0.5,
                )
                for i in range(layers)
            ]
            backend = SimpleNamespace(
                graph_mode=False,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )
            slot_pool = manager.resident_pool.device_slot_map[0]

            normal_table = table_cpu.to(device)
            swapped_table = table_cpu[[1, 0]].to(device)

            def set_step(step):
                req_ids = list(step["req_ids"])
                seq_lens = list(step["seq_lens"])
                positions = list(step["positions"])
                locs = []
                for row, (req_id, position, seq_len) in enumerate(
                    zip(req_ids, positions, seq_lens)
                ):
                    if req_id > 0 and seq_len > 0:
                        locs.append(int(mapping[req_id - 1, position].item()))
                    else:
                        locs.append(-1)
                inputs.req_pool_indices.copy_(
                    torch.tensor(req_ids, dtype=torch.int32, device=device)
                )
                inputs.seq_lens.copy_(
                    torch.tensor(seq_lens, dtype=torch.int32, device=device)
                )
                inputs.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
                inputs.positions.copy_(
                    torch.tensor(positions, dtype=torch.int64, device=device)
                )
                inputs.out_cache_loc.copy_(
                    torch.tensor(locs, dtype=torch.int64, device=device)
                )
                table.copy_(swapped_table if step.get("swap_table") else normal_table)
                return locs

            def update_fresh():
                packed = []
                for layer_id in range(layers):
                    values = torch.randn(
                        fresh[layer_id].shape,
                        generator=fresh_generator,
                    ).to(device=device, dtype=torch.bfloat16)
                    fresh[layer_id].copy_(values)
                    packed.append(
                        _pack_fp8_rows(
                            fresh[layer_id][..., :512].contiguous(),
                            fresh[layer_id][..., 512:].contiguous(),
                        ).cpu()
                    )
                return packed

            def run():
                plan = manager.lim_adapter.select(
                    query=idx_query,
                    weights=idx_weights,
                    key=key,
                    block_table=table,
                    forward_batch=inputs,
                    slot_pool=slot_pool,
                    query_scale=idx_query_scale,
                    key_scale=key_scale,
                )
                manager.prepare_copy_sfa_plan(plan)
                backend.forward_metadata.sparse_kv_lim_plan = plan
                outputs = []
                for layer, value in zip(layers_meta, fresh):
                    outputs.append(
                        forward_fused_sparse_kv_offload(
                            backend,
                            attn_q,
                            value[..., :512].contiguous(),
                            None,
                            layer,
                            inputs,
                            q_rope=attn_rope,
                            k_rope=value[..., 512:].contiguous(),
                            topk_indices=plan.source_ids,
                        ).clone()
                    )
                return plan, outputs

            def check(plan, outputs, step, fresh_packed):
                torch.npu.synchronize()
                source = plan.source_ids.cpu()
                req_ids = list(step["req_ids"])
                seq_lens = list(step["seq_lens"])
                locs = list(step["locs"])
                for layer_id in range(layers):
                    fresh_payload = _dequantize_packed_rows(fresh_packed[layer_id])
                    for row, phys in enumerate(locs):
                        if phys >= 0:
                            expected_packed_layers[layer_id][phys] = (
                                fresh_packed[layer_id][row]
                            )
                            expected_payload_layers[layer_id][phys] = fresh_payload[row]
                for row in range(batch):
                    req_id = req_ids[row]
                    seq_len = seq_lens[row]
                    active = req_id > 0 and seq_len > 0
                    assert bool(plan.valid_rows[row].cpu()) == active
                    if not active:
                        assert not bool(plan.sparse_rows[row].cpu())
                        for output in outputs:
                            assert torch.count_nonzero(output[row].cpu()) == 0
                        continue
                    assert int(manager.lim_adapter._pre_states[row].cpu()) == (
                        step["states"][row]
                    )
                    assert int(manager.lim_adapter._pre_cache_sizes[row].cpu()) == (
                        step["cache"][row]
                    )
                    miss = int(plan.miss_counts[row].cpu())
                    expected_miss = step["miss"][row]
                    if isinstance(expected_miss, tuple):
                        assert miss in expected_miss
                    else:
                        assert miss == expected_miss
                    dense = seq_len < capacity and seq_len <= 2048
                    mapping_row = mapping[req_id - 1].long()
                    if dense:
                        ids = torch.arange(seq_len, dtype=torch.long)
                    else:
                        assert bool(plan.sparse_rows[row].cpu())
                        scores = _fp8_paged_scores(
                            idx_query[row][None],
                            idx_query_scale[row][None],
                            idx_weights[row][None],
                            key,
                            key_scale,
                            table,
                            row=row,
                            length=seq_len,
                        )
                        assert_lim_topk_matches_scores(source[row][None], scores)
                        if row == 0 and step["name"] == "r1_cold":
                            for wrong_qs, wrong_ks in (
                                (torch.ones_like(idx_query_scale), key_scale),
                                (idx_query_scale, torch.ones_like(key_scale)),
                            ):
                                wrong = _fp8_paged_scores(
                                    idx_query[row][None],
                                    wrong_qs[row][None],
                                    idx_weights[row][None],
                                    key,
                                    wrong_ks,
                                    table,
                                    row=row,
                                    length=seq_len,
                                )
                                with pytest.raises(AssertionError):
                                    assert_lim_topk_matches_scores(
                                        source[row][None], wrong
                                    )
                        row_source = source[row]
                        mask = row_source >= 0
                        row_ids = row_source[mask].long()
                        assert torch.all(row_ids < seq_len)
                        phys_ids = mapping_row[row_ids]
                        slots = plan.device_slots[row][mask].long()
                        resident_row = int(plan.resident_safe_slots[row].cpu())
                        for layer_id in range(layers):
                            resident = manager.resident_pool.device_k_buffer[
                                layer_id
                            ].view(-1, PACKED_ROW_BYTES)
                            slot_rows = torch.tensor(
                                [
                                    resident_row * capacity + int(slot)
                                    for slot in slots
                                ],
                                dtype=torch.long,
                                device=device,
                            )
                            torch.testing.assert_close(
                                resident[slot_rows].cpu(),
                                expected_packed_layers[layer_id][phys_ids],
                                rtol=0,
                                atol=0,
                            )
                        ids = row_ids
                    phys_ids = mapping_row[ids]
                    for layer_id, output in enumerate(outputs):
                        actual = output[row].cpu().float().view(heads, 512)
                        expected = reference_attention(
                            attn_q[row].cpu(),
                            attn_rope[row].cpu(),
                            expected_payload_layers[layer_id],
                            phys_ids,
                            layers_meta[layer_id].scaling,
                        )
                        _assert_fp8_attention_close(
                            actual,
                            expected,
                            f"{step['name']} row={row} layer={layer_id}",
                        )

            steps = [
                {
                    "name": "r1_cold",
                    "req_ids": [1, 2],
                    "seq_lens": [length, length],
                    "positions": [length - 1, length - 1],
                    "states": [-2, -2],
                    "miss": [capacity, capacity],
                    "cache": [capacity, capacity],
                },
                {
                    "name": "r2_warm_decode",
                    "req_ids": [1, 2],
                    "seq_lens": [length + 1, length + 1],
                    "positions": [length, length],
                    "states": [-1, -1],
                    "miss": [1, 1],
                    "cache": [capacity, capacity],
                },
                {
                    "name": "r3_padding",
                    "req_ids": [1, 0],
                    "seq_lens": [length + 2, 0],
                    "positions": [length + 1, 0],
                    "states": [-1, None],
                    "miss": [1, None],
                    "cache": [capacity, None],
                },
                {
                    "name": "r4_join_request",
                    "req_ids": [1, 2],
                    "seq_lens": [length + 3, length + 75],
                    "positions": [length + 2, length + 74],
                    "states": [-1, -1],
                    # 74 new poison tokens; a tied B token evicted in r2 may
                    # add at most one extra miss depending on tie ordering.
                    "miss": [1, (74, 75)],
                    "cache": [capacity, capacity],
                },
                {
                    "name": "r5_mixed_dense_sparse",
                    "req_ids": [1, 2],
                    "seq_lens": [100, length + 76],
                    "positions": [99, length + 75],
                    "states": [-3, -1],
                    "miss": [0, 1],
                    "cache": [0, capacity],
                },
                {
                    "name": "r6_swap_after_reset",
                    "req_ids": [2, 1],
                    "seq_lens": [length + 4, length + 77],
                    "positions": [length + 3, length + 76],
                    "swap_table": True,
                    "reset": True,
                    "states": [-2, -2],
                    "miss": [capacity, capacity],
                    "cache": [capacity, capacity],
                },
            ]
            if not graph:
                step = steps[0]
                step["locs"] = set_step(step)
                fresh_packed = update_fresh()
                plan, outputs = run()
                check(plan, outputs, step, fresh_packed)
            else:
                # Warm up kernels and buffers with one eager cold step.
                warmup_locs = set_step(steps[0])
                warmup_fresh = update_fresh()
                run()
                torch.npu.synchronize()
                for layer_id in range(layers):
                    payload = _dequantize_packed_rows(warmup_fresh[layer_id])
                    for row, phys in enumerate(warmup_locs):
                        if phys >= 0:
                            expected_packed_layers[layer_id][phys] = (
                                warmup_fresh[layer_id][row]
                            )
                            expected_payload_layers[layer_id][phys] = payload[row]
                set_step(
                    {"req_ids": [0, 0], "seq_lens": [0, 0], "positions": [0, 0]}
                )
                captured = torch.npu.NPUGraph()
                with torch.npu.graph(captured):
                    plan, outputs = run()
                manager.resident_pool.reset_rows([1, 2])
                for step in steps:
                    if step.get("reset"):
                        manager.resident_pool.reset_rows([1, 2])
                    step["locs"] = set_step(step)
                    fresh_packed = update_fresh()
                    captured.replay()
                    check(plan, outputs, step, fresh_packed)
    finally:
        cleanup_manager(manager)


def test_fp8_manager_decode_eager():
    run_fp8_manager_decode(graph=False)


def test_fp8_manager_decode_graph_replay():
    run_fp8_manager_decode(graph=True)


def test_fp8_prefill_workspace_and_attention_dispatch():
    """C03: FP8 EXTEND publication, prefill plan, workspace and dispatch."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5500)
    device = "npu"
    heads = 8
    layers = 2
    context = 1024
    capacity = 2048
    batch = 2
    pages = context // 128
    key = torch.zeros((2 * pages, 128, 1, 128), dtype=torch.float8_e4m3fn, device=device)
    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(batch * context, dtype=torch.int64).view(batch, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = _fp8_index_pool(key, num_layers=layers)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=layers,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=heads,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
        prefill_workspace_tokens=512,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FP8SparseKVCacheManager(pool, FP8_TOPK, index_k_pool=index_pool)
            for buffer in manager.host_kv_buffer:
                buffer.zero_()
            lens = [130, 70]
            extends = [130, 70]
            prefixes = [0, 0]
            phys = mapping[0, :130].tolist() + mapping[1, :70].tolist()
            prefill_batch = make_extend_batch(
                req_ids=[1, 2],
                seq_lens=lens,
                prefixes=prefixes,
                extends=extends,
                out_cache_loc=phys,
                device=device,
            )
            host_block_table = torch.zeros((batch, pages), dtype=torch.int32)
            for row in range(batch):
                host_block_table[row] = torch.arange(pages, dtype=torch.int32) + row * pages
            host_block_table = host_block_table.to(device)
            prefill_batch.npu_dsa_token_shard_plan = None

            fresh = [
                torch.randn(200, 1, 576, dtype=torch.bfloat16, device=device)
                for _ in range(layers)
            ]
            layers_meta = [
                SimpleNamespace(
                    layer_id=i,
                    tp_k_head_num=1,
                    tp_q_head_num=heads,
                    scaling=576**-0.5,
                )
                for i in range(layers)
            ]
            calls = []

            def fake_forward_fp8_sparse(
                q_nope,
                q_pe,
                packed_kv,
                topk_indices,
                layer,
                ends,
                kv_lens,
                *,
                block_table,
                tile_size=None,
            ):
                calls.append(
                    SimpleNamespace(
                        q_nope_shape=tuple(q_nope.shape),
                        q_pe_shape=tuple(q_pe.shape),
                        packed_shape=tuple(packed_kv.shape),
                        packed_dtype=packed_kv.dtype,
                        packed_ptr=packed_kv.data_ptr(),
                        packed_cpu=packed_kv.view(torch.int8).squeeze(2).cpu().clone(),
                        topk_shape=tuple(topk_indices.shape),
                        layer_id=layer.layer_id,
                        ends=ends.cpu().clone(),
                        kv_lens=kv_lens.cpu().clone(),
                        block_table=block_table.cpu().clone(),
                        tile_size=tile_size,
                    )
                )
                return q_nope.reshape(q_nope.shape[0], -1)

            backend = SimpleNamespace(
                graph_mode=False,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    actual_seq_lengths_q=None,
                    actual_seq_lengths_kv=None,
                    block_tables=host_block_table,
                    sparse_kv_fused_prefill_plan=None,
                    sparse_kv_offload_rows=None,
                ),
                _forward_fp8_sparse=fake_forward_fp8_sparse,
            )
            q = torch.randn(200, heads, 512, dtype=torch.bfloat16, device=device)
            q_rope = torch.randn(200, heads, 64, dtype=torch.bfloat16, device=device)
            topk_indices = torch.zeros((200, FP8_TOPK), dtype=torch.int32, device=device)
            manager.resident_pool.short_resident_end.fill_(7)
            manager.resident_pool.last_prefix.fill_(9)

            expected_host = []
            expected_host_by_phys = []
            for layer_id, layer in enumerate(layers_meta):
                k = fresh[layer_id][..., :512].contiguous()
                k_rope = fresh[layer_id][..., 512:].contiguous()
                packed_expected = _pack_fp8_rows(k, k_rope).cpu()
                expected_host.append(packed_expected)
                host_by_phys = torch.zeros(
                    (manager.host_token_capacity, PACKED_ROW_BYTES),
                    dtype=torch.int8,
                )
                for idx, physical in enumerate(phys):
                    host_by_phys[physical] = packed_expected[idx]
                expected_host_by_phys.append(host_by_phys)
                output = forward_fused_sparse_kv_offload(
                    backend,
                    q,
                    k,
                    None,
                    layer,
                    prefill_batch,
                    q_rope=q_rope,
                    k_rope=k_rope,
                    topk_indices=topk_indices,
                )
                torch.npu.synchronize()
                assert tuple(output.shape) == (200, heads * 512)
                host = manager.host_kv_buffer[layer_id].view(-1, PACKED_ROW_BYTES).cpu()
                for idx, physical in enumerate(phys):
                    torch.testing.assert_close(
                        host[physical], packed_expected[idx], rtol=0, atol=0
                    )
                if layer_id == 0:
                    assert manager.resident_pool.short_resident_end[0, 1:3].cpu().tolist() == [
                        -1,
                        -1,
                    ]
                    assert manager.resident_pool.short_resident_end[1, 1:3].cpu().tolist() == [
                        7,
                        7,
                    ]
            assert manager.resident_pool.short_resident_end[:2, 1:3].cpu().tolist() == [
                [-1, -1],
                [-1, -1],
            ]
            assert torch.all(manager.resident_pool.last_prefix == 9)

            plan = backend.forward_metadata.sparse_kv_fused_prefill_plan
            expected_plan = _expected_fp8_prefill_plan(
                lens, host_block_table.cpu(), 128
            )
            assert plan is not None
            assert plan.total_pages == 3
            assert plan.total_pages == expected_plan["total_pages"]
            torch.testing.assert_close(
                plan.source.cpu(), expected_plan["source"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                plan.destination.cpu(),
                expected_plan["destination"],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                plan.valid.cpu(), expected_plan["valid"], rtol=0, atol=0
            )
            torch.testing.assert_close(
                plan.block_table.cpu(), expected_plan["block_table"], rtol=0, atol=0
            )
            assert len(calls) == layers
            ws_ptr = manager.prefill_packed.data_ptr()
            page_offsets = [(0, 0), (0, 1), (1, 0)]
            for layer_id, call in enumerate(calls):
                assert call.packed_dtype == torch.float8_e4m3fn
                assert call.packed_shape == (3, 128, 1, PACKED_ROW_BYTES)
                assert call.packed_ptr == ws_ptr
                assert call.layer_id == layer_id
                assert call.ends.tolist() == [130, 200]
                assert call.kv_lens.tolist() == [130, 70]
                assert call.block_table.tolist() == [[0, 1], [2, 0]]
                assert call.tile_size == DSA_KV_QUANT_BLOCK_SIZE
                expected_pages = torch.zeros(
                    (3, 128, PACKED_ROW_BYTES), dtype=torch.int8
                )
                for page_idx, (row, logical_page) in enumerate(page_offsets):
                    remaining = lens[row] - logical_page * 128
                    valid_rows = min(remaining, 128)
                    src_start = int(host_block_table[row, logical_page].item()) * 128
                    if valid_rows > 0:
                        expected_pages[page_idx, :valid_rows] = expected_host_by_phys[
                            layer_id
                        ][src_start : src_start + valid_rows]
                torch.testing.assert_close(
                    call.packed_cpu, expected_pages, rtol=0, atol=0
                )
            assert backend.forward_metadata.block_tables.tolist() == [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [8, 9, 10, 11, 12, 13, 14, 15],
            ]

            # Seed distinct non-zero markers on host pages 0..4 so workspace
            # offset/fallback tests cannot pass by copying nothing.
            host_dev = manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES)
            for page in range(5):
                host_dev[page * 128 : (page + 1) * 128].fill_((page + 1) * 11)
            torch.npu.synchronize()
            host_layer0 = host_dev.cpu()
            assert int(host_layer0[3 * 128, 0].item()) == 44

            def one_page_plan(seq_len, table_row):
                batch_row = SimpleNamespace(
                    batch_size=1,
                    seq_lens=torch.tensor([seq_len], dtype=torch.int32, device=device),
                    seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
                )
                table_row = torch.tensor(
                    [table_row], dtype=torch.int32, device=device
                )
                return make_fp8_prefill_plan(batch_row, table_row, 128), table_row

            # Exactly 4 pages (workspace capacity) reuses the workspace buffer.
            exact_plan, _ = one_page_plan(512, [0, 1, 2, 3])
            assert exact_plan.total_pages == 4
            exact_packed = manager.get_packed_prefill_kv(
                0, exact_plan, cacheable=True, first_use=True
            )
            assert exact_packed.data_ptr() == ws_ptr
            assert tuple(exact_packed.shape) == (4, 128, 1, PACKED_ROW_BYTES)

            # 1 page reuses workspace and offsets host pages by host_block_table.
            one_plan, one_table = one_page_plan(1, [3])
            assert one_plan.total_pages == 1
            one_packed = manager.get_packed_prefill_kv(
                0, one_plan, cacheable=True, first_use=True
            )
            assert one_packed.data_ptr() == ws_ptr
            assert tuple(one_packed.shape) == (1, 128, 1, PACKED_ROW_BYTES)
            one_expected = torch.zeros(
                (1, 128, PACKED_ROW_BYTES), dtype=torch.int8
            )
            one_expected[0, 0] = host_layer0[int(one_table[0, 0].item()) * 128]
            assert torch.all(one_expected[0, 0] == 44)
            torch.testing.assert_close(
                one_packed.view(torch.int8).squeeze(2).cpu(),
                one_expected,
                rtol=0,
                atol=0,
            )

            # 0 pages returns a zeroed fresh buffer without touching workspace.
            empty_plan, _ = one_page_plan(0, [0])
            assert empty_plan.total_pages == 0
            empty_packed = manager.get_packed_prefill_kv(
                0, empty_plan, cacheable=True, first_use=True
            )
            assert empty_packed.data_ptr() != ws_ptr
            assert tuple(empty_packed.shape) == (1, 128, 1, PACKED_ROW_BYTES)
            assert torch.count_nonzero(empty_packed.view(torch.int8)) == 0

            # total_pages beyond the workspace falls back to a zeroed fresh buffer
            # whose valid rows still match host publication.
            long_batch = SimpleNamespace(
                batch_size=1,
                seq_lens=torch.tensor([600], dtype=torch.int32, device=device),
                seq_lens_cpu=torch.tensor([600], dtype=torch.int32),
            )
            long_table = torch.tensor(
                [[0, 1, 2, 3, 4]], dtype=torch.int32, device=device
            )
            long_plan = make_fp8_prefill_plan(long_batch, long_table, 128)
            assert long_plan.total_pages == 5
            fallback = manager.get_packed_prefill_kv(
                0, long_plan, cacheable=True, first_use=True
            )
            assert fallback.dtype == torch.float8_e4m3fn
            assert tuple(fallback.shape) == (5, 128, 1, PACKED_ROW_BYTES)
            assert fallback.data_ptr() != ws_ptr
            expected_long = _expected_fp8_prefill_plan(
                [600], long_table.cpu(), 128
            )
            expected_long_pages = torch.zeros(
                (5, 128, PACKED_ROW_BYTES), dtype=torch.int8
            )
            for page in range(5):
                start = page * 128
                for row in range(128):
                    src_row = int(expected_long["source"][start + row].item())
                    if bool(expected_long["valid"][start + row]):
                        expected_long_pages[page, row] = host_layer0[src_row]
            torch.testing.assert_close(
                fallback.view(torch.int8).squeeze(2).cpu(),
                expected_long_pages,
                rtol=0,
                atol=0,
            )
            assert torch.count_nonzero(
                fallback.view(torch.int8).squeeze(2)[4, 88:].cpu()
            ) == 0
            fresh_buf = manager.get_packed_prefill_kv(
                0, plan, cacheable=False, first_use=True
            )
            assert fresh_buf.data_ptr() != ws_ptr
    finally:
        cleanup_manager(manager)


def _make_lim_scale_query(batch, device="npu"):
    half = FP8_INDEX_HEADS // 2
    query_f32 = torch.zeros((batch, FP8_INDEX_HEADS, FP8_INDEX_DIM))
    query_f32[:, :half, 0] = 1.0
    query_f32[:, half:, 1] = 1.0
    query = query_f32.to(device=device).to(torch.float8_e4m3fn)
    query_scale = torch.ones((batch, FP8_INDEX_HEADS), dtype=torch.float32)
    query_scale[:, :half] = 2.0
    query_scale[:, half:] = 4.0
    query_scale = query_scale.to(device=device)
    weights = torch.full(
        (batch, FP8_INDEX_HEADS),
        1.0 / half,
        dtype=torch.bfloat16,
        device=device,
    )
    return query, query_scale, weights


def test_fp8_lim_topk_boundary_and_ties():
    """A5-K08: TopK rank-2048/2049 boundary and tied-score equivalence."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5700)
    device = "npu"
    batch = 2
    capacity = 2048
    length = 2049
    context = 2176
    pages = context // 128
    table_cpu = _paged_table(batch, pages)
    table = table_cpu.to(device)
    key = torch.zeros(
        (batch * pages, 128, 1, 128),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    index_pool = _fp8_index_pool(key, num_layers=1)
    budget = make_budget(
        request_rows=batch,
        resident_rows=batch,
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=FP8_INDEX_HEADS,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
    )
    bind_budget(budget, index_pool)
    adapter = FP8DecodeAdapter(
        budget,
        device=device,
        last_prefix=torch.full(
            (budget.resident_rows + 1,), -1, dtype=torch.int32, device=device
        ),
        request_to_resident=None,
    )
    slot_pool = torch.full(
        (budget.resident_rows + 1, context), -1, dtype=torch.int32, device=device
    )
    query, query_scale, weights = _make_lim_scale_query(batch)

    def make_inputs():
        return SimpleNamespace(
            batch_size=batch,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int32, device=device),
            seq_lens=torch.tensor([length, length], dtype=torch.int32, device=device),
            seq_lens_cpu=torch.tensor([length, length], dtype=torch.int32),
            positions=torch.tensor(
                [length - 1, length - 1], dtype=torch.int64, device=device
            ),
            out_cache_loc=torch.tensor(
                [length - 1, length - 1], dtype=torch.int32, device=device
            ),
            spec_info=None,
        )

    row_sets = [
        (list(range(1, length)), [0]),
        (list(range(length - 1)), [length - 1]),
    ]
    key_f32 = torch.full((batch * pages, 128, 1, 128), -8.0, dtype=torch.float32)
    scale_f32 = torch.ones((batch * pages, 128, 1), dtype=torch.float32)
    for row, (high, alt) in enumerate(row_sets):
        _write_logical_key(
            key_f32, table_cpu, row, high, 0.0, 3.0, scale=4.0, scale_f32=scale_f32
        )
        _write_logical_key(
            key_f32, table_cpu, row, alt, 16.0, 0.0, scale=1.0, scale_f32=scale_f32
        )
    boundary_key = key_f32.to(device=device).to(torch.float8_e4m3fn)
    boundary_scale = scale_f32.to(device=device)
    boundary_plan = adapter.select(
        query=query,
        weights=weights,
        key=boundary_key,
        block_table=table,
        forward_batch=make_inputs(),
        slot_pool=slot_pool,
        query_scale=query_scale,
        key_scale=boundary_scale,
    )
    torch.npu.synchronize()
    for row, (high, _) in enumerate(row_sets):
        scores = _fp8_paged_scores(
            query[row][None],
            query_scale[row][None],
            weights[row][None],
            boundary_key,
            boundary_scale,
            table,
            row=row,
            length=length,
        )
        assert_lim_topk_matches_scores(boundary_plan.source_ids[row][None], scores)
        assert set(boundary_plan.source_ids[row].cpu().tolist()) == set(high)
    assert adapter._pre_states[:2].cpu().tolist() == [-2, -2]

    # All visible tokens tied: legal-equivalence branch must accept any
    # 2048-token subset, with unique in-range ids.
    tie_key_f32 = torch.full((batch * pages, 128, 1, 128), -8.0, dtype=torch.float32)
    tie_scale_f32 = torch.ones((batch * pages, 128, 1), dtype=torch.float32)
    all_positions = list(range(length))
    for row in range(batch):
        _write_logical_key(
            tie_key_f32,
            table_cpu,
            row,
            all_positions,
            0.0,
            3.0,
            scale=4.0,
            scale_f32=tie_scale_f32,
        )
    tie_key = tie_key_f32.to(device=device).to(torch.float8_e4m3fn)
    tie_scale = tie_scale_f32.to(device=device)
    tie_plan = adapter.select(
        query=query,
        weights=weights,
        key=tie_key,
        block_table=table,
        forward_batch=make_inputs(),
        slot_pool=torch.full_like(slot_pool, -1),
        query_scale=query_scale,
        key_scale=tie_scale,
    )
    torch.npu.synchronize()
    for row in range(batch):
        scores = _fp8_paged_scores(
            query[row][None],
            query_scale[row][None],
            weights[row][None],
            tie_key,
            tie_scale,
            table,
            row=row,
            length=length,
        )
        assert_lim_topk_matches_scores(tie_plan.source_ids[row][None], scores)
        ids = tie_plan.source_ids[row].cpu().long()
        ids = ids[ids >= 0]
        assert ids.numel() == FP8_TOPK
        assert torch.unique(ids).numel() == FP8_TOPK
        assert torch.all(ids < length)


def test_fp8_attention_error_injection_guards():
    """A5-C04c: guard sensitivity for zero/bias/cross-request/head/stale errors."""
    torch.manual_seed(5650)
    expected = torch.randn(2, 8, 512)
    output = expected + 0.005 * torch.randn_like(expected)
    _assert_fp8_attention_close(output, expected, "clean")
    injections = {
        "zero_output": torch.zeros_like(output),
        "scale_0.8": output * 0.8,
        "swapped_rows": output.flip(0),
        "swapped_heads": output.flip(1),
        "stale_previous": expected + 0.5,
    }
    for name, injected in injections.items():
        with pytest.raises(AssertionError):
            _assert_fp8_attention_close(injected, expected, name)


def _prefill_topk_indices(prefixes, extends, device="npu"):
    rows = []
    for prefix, extend in zip(prefixes, extends):
        for offset in range(extend):
            pos = prefix + offset
            ids = torch.arange(FP8_TOPK, dtype=torch.int32)
            ids[pos + 1 :] = -1
            rows.append(ids)
    return torch.stack(rows).to(device=device, dtype=torch.int32)


def test_fp8_prefill_attention_numeric():
    """A5-C04b: real FP8 prefill attention numerics (ordinary/prefix/chunked)."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5600)
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
    )

    device = "npu"
    heads = 8
    context = 1024
    capacity = 2048
    batch = 2
    pages = context // 128
    key = torch.zeros(
        (batch * pages, 128, 1, 128), dtype=torch.float8_e4m3fn, device=device
    )
    pool = ReqToTokenPool(2, context, device, False)
    mapping = torch.arange(batch * context, dtype=torch.int64).view(batch, context)
    pool.req_to_token[1, :context] = mapping[0].to(device)
    pool.req_to_token[2, :context] = mapping[1].to(device)
    index_pool = _fp8_index_pool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=heads,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
        prefill_workspace_tokens=1024,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FP8SparseKVCacheManager(pool, FP8_TOPK, index_k_pool=index_pool)
            for buffer in manager.host_kv_buffer:
                buffer.zero_()
            host_block_table = torch.zeros((batch, pages), dtype=torch.int32)
            for row in range(batch):
                host_block_table[row] = (
                    torch.arange(pages, dtype=torch.int32) + row * pages
                )
            host_block_table = host_block_table.to(device)
            layer = SimpleNamespace(
                layer_id=0,
                tp_k_head_num=1,
                tp_q_head_num=heads,
                scaling=576**-0.5,
            )
            backend = SimpleNamespace(
                graph_mode=False,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
            )
            backend._forward_fp8_sparse = types.MethodType(
                AscendAttnBackend._forward_fp8_sparse, backend
            )

            def run_prefill(prefixes, extends, k_nope, k_rope, q, q_rope):
                seq_lens = [p + e for p, e in zip(prefixes, extends)]
                phys = []
                for row, (prefix, extend) in enumerate(zip(prefixes, extends)):
                    phys.extend(mapping[row, prefix : prefix + extend].tolist())
                batch_obj = make_extend_batch(
                    req_ids=[1, 2],
                    seq_lens=seq_lens,
                    prefixes=prefixes,
                    extends=extends,
                    out_cache_loc=phys,
                    device=device,
                )
                batch_obj.npu_dsa_token_shard_plan = None
                topk = _prefill_topk_indices(prefixes, extends, device)
                backend.forward_metadata = SimpleNamespace(
                    actual_seq_lengths_q=None,
                    actual_seq_lengths_kv=None,
                    block_tables=host_block_table,
                    sparse_kv_fused_prefill_plan=None,
                    sparse_kv_offload_rows=None,
                )
                output = forward_fused_sparse_kv_offload(
                    backend,
                    q,
                    k_nope,
                    None,
                    layer,
                    batch_obj,
                    q_rope=q_rope,
                    k_rope=k_rope,
                    topk_indices=topk,
                )
                torch.npu.synchronize()
                return output

            def check_output(output, prefixes, extends, payloads, q, q_rope):
                total = q.shape[0]
                assert output.numel() == total * heads * 512
                actual = output.cpu().float().reshape(total, heads, 512)
                cursor = 0
                for row, (prefix, extend) in enumerate(zip(prefixes, extends)):
                    payload = payloads[row]
                    for local in range(extend):
                        pos = prefix + local
                        expected = reference_attention(
                            q[cursor].cpu(),
                            q_rope[cursor].cpu(),
                            payload,
                            torch.arange(pos + 1),
                            layer.scaling,
                        )
                        _assert_fp8_attention_close(
                            actual[cursor],
                            expected,
                            f"prefill row={row} pos={pos}",
                        )
                        cursor += 1

            # Ordinary prefill with non-full pages [130, 70].
            prefixes, extends = [0, 0], [130, 70]
            tokens = sum(extends)
            k = torch.randn(tokens, 1, 576, dtype=torch.bfloat16, device=device)
            q = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, device=device)
            q_rope = torch.randn(tokens, heads, 64, dtype=torch.bfloat16, device=device)
            output = run_prefill(
                prefixes,
                extends,
                k[..., :512].contiguous(),
                k[..., 512:].contiguous(),
                q,
                q_rope,
            )
            packed = _pack_fp8_rows(
                k[..., :512].contiguous(), k[..., 512:].contiguous()
            ).cpu()
            payload = _dequantize_packed_rows(packed)
            check_output(
                output, prefixes, extends, [payload[:130], payload[130:]], q, q_rope
            )

            # Chunked prefill with a non-zero prefix on both requests.
            chunk1_prefix, chunk1_extend = [0, 0], [64, 128]
            tokens1 = sum(chunk1_extend)
            k1 = torch.randn(tokens1, 1, 576, dtype=torch.bfloat16, device=device)
            q1 = torch.randn(tokens1, heads, 512, dtype=torch.bfloat16, device=device)
            q_rope1 = torch.randn(
                tokens1, heads, 64, dtype=torch.bfloat16, device=device
            )
            out1 = run_prefill(
                chunk1_prefix,
                chunk1_extend,
                k1[..., :512].contiguous(),
                k1[..., 512:].contiguous(),
                q1,
                q_rope1,
            )
            p1 = _pack_fp8_rows(
                k1[..., :512].contiguous(), k1[..., 512:].contiguous()
            ).cpu()
            pay1 = _dequantize_packed_rows(p1)
            payload_req = [pay1[:64], pay1[64:]]
            check_output(out1, chunk1_prefix, chunk1_extend, payload_req, q1, q_rope1)

            chunk2_prefix, chunk2_extend = [64, 128], [50, 70]
            tokens2 = sum(chunk2_extend)
            k2 = torch.randn(tokens2, 1, 576, dtype=torch.bfloat16, device=device)
            q2 = torch.randn(tokens2, heads, 512, dtype=torch.bfloat16, device=device)
            q_rope2 = torch.randn(
                tokens2, heads, 64, dtype=torch.bfloat16, device=device
            )
            out2 = run_prefill(
                chunk2_prefix,
                chunk2_extend,
                k2[..., :512].contiguous(),
                k2[..., 512:].contiguous(),
                q2,
                q_rope2,
            )
            p2 = _pack_fp8_rows(
                k2[..., :512].contiguous(), k2[..., 512:].contiguous()
            ).cpu()
            pay2 = _dequantize_packed_rows(p2)
            payload_req2 = [
                torch.cat((payload_req[0], pay2[:50]), dim=0),
                torch.cat((payload_req[1], pay2[50:]), dim=0),
            ]
            check_output(
                out2, chunk2_prefix, chunk2_extend, payload_req2, q2, q_rope2
            )
            assert manager.resident_pool.short_resident_end[0, 1:3].cpu().tolist() == [
                -1,
                -1,
            ]
    finally:
        cleanup_manager(manager)


def test_fp8_prefill_then_multistep_decode_thresholds():
    """A5-C06/C07/C08/C09/C11: prefill -> multi-step decode across 2047/2048/2049."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5800)
    device = "npu"
    heads = 8
    capacity = 2048
    context = 2176
    pages = context // 128
    mapping_generator = torch.Generator().manual_seed(5801)
    # P2-02: page-level permutation (inter-page discrete, intra-page contiguous)
    # for request 1, paired with a token-level permutation for the reused slot.
    page_ids = torch.randperm(pages, generator=mapping_generator).long()
    mapping_req1 = (
        page_ids[:, None] * 128 + torch.arange(128, dtype=torch.long)[None, :]
    ).reshape(-1)
    mapping_new_slot = torch.randperm(context, generator=mapping_generator).long()
    assert mapping_req1.numel() == context and mapping_new_slot.numel() == context

    key_table_cpu = torch.randperm(pages, generator=mapping_generator).to(
        torch.int32
    ).view(1, pages)
    key_table = key_table_cpu.to(device)
    key_f32 = torch.full((pages, 128, 1, 128), -8.0, dtype=torch.float32)
    scale_f32 = torch.ones((pages, 128, 1), dtype=torch.float32)
    high = list(range(1, 2049))
    alt = [0]
    future = list(range(2049, context))
    _write_logical_key(
        key_f32, key_table_cpu, 0, high, 0.0, 3.0, scale=4.0, scale_f32=scale_f32
    )
    _write_logical_key(
        key_f32, key_table_cpu, 0, alt, 16.0, 0.0, scale=1.0, scale_f32=scale_f32
    )
    _write_logical_key(
        key_f32, key_table_cpu, 0, future, 0.0, 16.0, scale=4.0, scale_f32=scale_f32
    )
    key = key_f32.to(device=device).to(torch.float8_e4m3fn)
    key_scale = scale_f32.to(device=device)
    idx_query, idx_query_scale, idx_weights = _make_lim_scale_query(1)

    pool = ReqToTokenPool(2, context, device, False)
    pool.req_to_token[1, :context] = mapping_req1.to(device)
    index_pool = _fp8_index_pool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=heads,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FP8SparseKVCacheManager(pool, FP8_TOPK, index_k_pool=index_pool)
            generator = torch.Generator().manual_seed(5802)
            latent = torch.randn(context, 1, 512, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            rope = torch.randn(context, 1, 64, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            packed = _pack_fp8_rows(latent, rope)
            manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES).copy_(packed)
            expected_packed = packed.cpu()
            expected_payload = _dequantize_packed_rows(expected_packed)

            layer = SimpleNamespace(
                layer_id=0,
                tp_k_head_num=1,
                tp_q_head_num=heads,
                scaling=576**-0.5,
            )
            # Prefill publication in two chunks through real FP8 offload_v2.
            for prefix, extend, chunk_tokens in ((0, 1024, 1024), (1024, 1022, 1022)):
                seq_len = prefix + extend
                phys = mapping_req1[prefix : prefix + extend].tolist()
                prefill_batch = make_extend_batch(
                    req_ids=[1],
                    seq_lens=[seq_len],
                    prefixes=[prefix],
                    extends=[extend],
                    out_cache_loc=phys,
                    device=device,
                )
                prefill_batch.npu_dsa_token_shard_plan = None
                k_chunk = torch.randn(
                    chunk_tokens, 1, 576, generator=generator
                ).to(device=device, dtype=torch.bfloat16)
                chunk_packed = _pack_fp8_rows(
                    k_chunk[..., :512].contiguous(),
                    k_chunk[..., 512:].contiguous(),
                )
                manager.offload_v2(
                    k_chunk[..., :512].contiguous(),
                    k_chunk[..., 512:].contiguous(),
                    layer,
                    prefill_batch,
                )
                torch.npu.synchronize()
                chunk_packed_cpu = chunk_packed.cpu()
                host = manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES).cpu()
                torch.testing.assert_close(
                    host[phys], chunk_packed_cpu, rtol=0, atol=0
                )
                expected_packed[phys] = chunk_packed_cpu
                expected_payload[phys] = _dequantize_packed_rows(chunk_packed_cpu)
            assert manager.resident_pool.short_resident_end[0, 1].cpu().item() == -1

            backend = SimpleNamespace(
                graph_mode=False,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )
            previous_fresh = None

            def decode_step(
                req_id,
                seq_len,
                mapping_row,
                expected_state,
                expected_miss,
                expected_cache,
                expect_slot=None,
            ):
                nonlocal previous_fresh
                pos = seq_len - 1
                phys = int(mapping_row[pos].item())
                inputs = SimpleNamespace(
                    batch_size=1,
                    forward_mode=ForwardMode.DECODE,
                    req_pool_indices=torch.tensor(
                        [req_id], dtype=torch.int32, device=device
                    ),
                    seq_lens=torch.tensor(
                        [seq_len], dtype=torch.int32, device=device
                    ),
                    seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
                    positions=torch.tensor([pos], dtype=torch.int64, device=device),
                    out_cache_loc=torch.tensor(
                        [phys], dtype=torch.int64, device=device
                    ),
                    spec_info=None,
                )
                fresh = torch.randn(1, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                attn_q = torch.randn(1, heads, 512, dtype=torch.bfloat16, device=device)
                attn_rope = torch.randn(
                    1, heads, 64, dtype=torch.bfloat16, device=device
                )
                plan = manager.lim_adapter.select(
                    query=idx_query,
                    weights=idx_weights,
                    key=key,
                    block_table=key_table,
                    forward_batch=inputs,
                    slot_pool=manager.resident_pool.device_slot_map[0],
                    query_scale=idx_query_scale,
                    key_scale=key_scale,
                )
                manager.prepare_copy_sfa_plan(plan)
                backend.forward_metadata.sparse_kv_lim_plan = plan
                output = forward_fused_sparse_kv_offload(
                    backend,
                    attn_q,
                    fresh[..., :512].contiguous(),
                    None,
                    layer,
                    inputs,
                    q_rope=attn_rope,
                    k_rope=fresh[..., 512:].contiguous(),
                    topk_indices=plan.source_ids,
                ).clone()
                torch.npu.synchronize()
                fresh_packed = _pack_fp8_rows(
                    fresh[..., :512].contiguous(),
                    fresh[..., 512:].contiguous(),
                ).cpu()
                if previous_fresh is not None:
                    assert not torch.equal(fresh_packed, previous_fresh)
                previous_fresh = fresh_packed
                expected_packed[phys] = fresh_packed[0]
                expected_payload[phys] = _dequantize_packed_rows(fresh_packed)[0]
                assert manager.lim_adapter._pre_states[:1].cpu().tolist() == [
                    expected_state
                ]
                assert manager.lim_adapter._pre_cache_sizes[0].cpu().item() == (
                    expected_cache
                )
                assert int(plan.miss_counts[0].cpu()) == expected_miss
                if expect_slot is not None:
                    assert int(plan.resident_safe_slots[0].cpu()) == expect_slot
                dense = seq_len < capacity and seq_len <= 2048
                if dense:
                    ids = torch.arange(seq_len, dtype=torch.long)
                else:
                    scores = _fp8_paged_scores(
                        idx_query[0][None],
                        idx_query_scale[0][None],
                        idx_weights[0][None],
                        key,
                        key_scale,
                        key_table,
                        row=0,
                        length=seq_len,
                    )
                    assert_lim_topk_matches_scores(plan.source_ids[0][None], scores)
                    row_ids = plan.source_ids[0].cpu().long()
                    row_ids = row_ids[row_ids >= 0]
                    assert torch.all(row_ids < seq_len)
                    source_mask = plan.source_ids[0].cpu().long() >= 0
                    slots = plan.device_slots[0].cpu().long()[source_mask]
                    resident = manager.resident_pool.device_k_buffer[0].view(
                        -1, PACKED_ROW_BYTES
                    )
                    resident_row = int(plan.resident_safe_slots[0].cpu())
                    slot_rows = torch.tensor(
                        [resident_row * capacity + int(slot) for slot in slots],
                        dtype=torch.long,
                        device=device,
                    )
                    phys_ids = mapping_row[row_ids]
                    torch.testing.assert_close(
                        resident[slot_rows].cpu(),
                        expected_packed[phys_ids],
                        rtol=0,
                        atol=0,
                    )
                    ids = row_ids
                phys_ids = mapping_row[ids]
                actual = output.cpu().float().view(1, heads, 512)[0]
                expected = reference_attention(
                    attn_q[0].cpu(),
                    attn_rope[0].cpu(),
                    expected_payload,
                    phys_ids,
                    layer.scaling,
                )
                _assert_fp8_attention_close(
                    actual, expected, f"decode seq_len={seq_len} req={req_id}"
                )

            decode_step(1, 2047, mapping_req1, -3, 0, 0, expect_slot=1)
            decode_step(
                1, 2048, mapping_req1, -2, capacity, capacity, expect_slot=1
            )
            decode_step(
                1, 2049, mapping_req1, -1, 1, capacity, expect_slot=1
            )
            # P1-02: release slot 1 and re-admit a new request on the SAME slot
            # with a new physical mapping and a clearly different KV dataset.
            old_payload = expected_payload.clone()
            manager.resident_pool.reset_rows([1])
            torch.npu.synchronize()
            assert manager.resident_pool.last_prefix[1].cpu().item() == -1
            pool.req_to_token[1, :context] = mapping_new_slot.to(device)
            new_latent = (
                torch.randn(context, 1, 512, generator=generator) + 5.0
            ).to(device=device, dtype=torch.bfloat16)
            new_rope = (
                torch.randn(context, 1, 64, generator=generator) * 2.0 - 3.0
            ).to(device=device, dtype=torch.bfloat16)
            new_packed = _pack_fp8_rows(new_latent, new_rope)
            manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES).copy_(new_packed)
            new_packed_cpu = new_packed.cpu()
            new_payload = _dequantize_packed_rows(new_packed_cpu)
            expected_packed[:] = new_packed_cpu
            expected_payload[:] = new_payload
            assert not torch.allclose(
                new_payload[mapping_new_slot[:32]],
                old_payload[mapping_new_slot[:32]],
                atol=0.5,
            )
            decode_step(
                1,
                2050,
                mapping_new_slot,
                -2,
                capacity,
                capacity,
                expect_slot=1,
            )
    finally:
        cleanup_manager(manager)


def test_fp8_decode_threshold_capacity_4096():
    """A5-C06b: 4095/4096/4097 boundary with capacity=4096 and top_k=2048."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(5900)
    device = "npu"
    heads = 8
    capacity = 4096
    context = 4224
    pages = context // 128
    key_length = capacity + 1
    mapping_generator = torch.Generator().manual_seed(5901)
    page_ids = torch.randperm(pages, generator=mapping_generator).long()
    mapping_row = (
        page_ids[:, None] * 128 + torch.arange(128, dtype=torch.long)[None, :]
    ).reshape(-1)
    table_cpu = torch.randperm(pages, generator=mapping_generator).to(
        torch.int32
    ).view(1, pages)
    table = table_cpu.to(device)
    key, key_scale, idx_query, idx_query_scale, idx_weights, _, _ = (
        _make_scaled_lim_inputs(1, pages, key_length, context, table_cpu)
    )
    pool = ReqToTokenPool(2, context, device, False)
    pool.req_to_token[1, :context] = mapping_row.to(device)
    index_pool = _fp8_index_pool(key, num_layers=1)
    budget = make_budget(
        request_rows=pool.req_to_token.shape[0],
        context_len=context,
        cache_tokens=capacity,
        num_layers=1,
        top_k=FP8_TOPK,
        copy_sfa_query_heads=heads,
        max_query_width=1,
        kv_dtype=torch.float8_e4m3fn,
        kv_bytes_per_token=PACKED_ROW_BYTES,
    )
    bind_budget(budget, index_pool)
    manager = None
    try:
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            manager = FP8SparseKVCacheManager(pool, FP8_TOPK, index_k_pool=index_pool)
            generator = torch.Generator().manual_seed(5902)
            latent = torch.randn(context, 1, 512, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            rope = torch.randn(context, 1, 64, generator=generator).to(
                device=device, dtype=torch.bfloat16
            )
            packed = _pack_fp8_rows(latent, rope)
            manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES).copy_(packed)
            expected_packed = packed.cpu()
            expected_payload = _dequantize_packed_rows(expected_packed)
            layer = SimpleNamespace(
                layer_id=0,
                tp_k_head_num=1,
                tp_q_head_num=heads,
                scaling=576**-0.5,
            )
            for prefix, extend in ((0, 2048), (2048, 2047)):
                seq_len = prefix + extend
                phys = mapping_row[prefix : prefix + extend].tolist()
                prefill_batch = make_extend_batch(
                    req_ids=[1],
                    seq_lens=[seq_len],
                    prefixes=[prefix],
                    extends=[extend],
                    out_cache_loc=phys,
                    device=device,
                )
                prefill_batch.npu_dsa_token_shard_plan = None
                k_chunk = torch.randn(extend, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                chunk_packed = _pack_fp8_rows(
                    k_chunk[..., :512].contiguous(),
                    k_chunk[..., 512:].contiguous(),
                )
                manager.offload_v2(
                    k_chunk[..., :512].contiguous(),
                    k_chunk[..., 512:].contiguous(),
                    layer,
                    prefill_batch,
                )
                torch.npu.synchronize()
                chunk_packed_cpu = chunk_packed.cpu()
                host = manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES).cpu()
                torch.testing.assert_close(
                    host[phys], chunk_packed_cpu, rtol=0, atol=0
                )
                expected_packed[phys] = chunk_packed_cpu
                expected_payload[phys] = _dequantize_packed_rows(chunk_packed_cpu)
            backend = SimpleNamespace(
                graph_mode=False,
                device=device,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sparse_kv_manager=manager,
                forward_metadata=SimpleNamespace(
                    sparse_kv_lim_plan=None,
                    sparse_kv_offload_rows=None,
                ),
            )
            previous_fresh = None

            def step(seq_len, expected_state, expected_miss, expected_cache):
                nonlocal previous_fresh
                pos = seq_len - 1
                phys = int(mapping_row[pos].item())
                inputs = SimpleNamespace(
                    batch_size=1,
                    forward_mode=ForwardMode.DECODE,
                    req_pool_indices=torch.tensor(
                        [1], dtype=torch.int32, device=device
                    ),
                    seq_lens=torch.tensor(
                        [seq_len], dtype=torch.int32, device=device
                    ),
                    seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
                    positions=torch.tensor([pos], dtype=torch.int64, device=device),
                    out_cache_loc=torch.tensor(
                        [phys], dtype=torch.int64, device=device
                    ),
                    spec_info=None,
                )
                fresh = torch.randn(1, 1, 576, generator=generator).to(
                    device=device, dtype=torch.bfloat16
                )
                attn_q = torch.randn(1, heads, 512, dtype=torch.bfloat16, device=device)
                attn_rope = torch.randn(
                    1, heads, 64, dtype=torch.bfloat16, device=device
                )
                plan = manager.lim_adapter.select(
                    query=idx_query,
                    weights=idx_weights,
                    key=key,
                    block_table=table,
                    forward_batch=inputs,
                    slot_pool=manager.resident_pool.device_slot_map[0],
                    query_scale=idx_query_scale,
                    key_scale=key_scale,
                )
                manager.prepare_copy_sfa_plan(plan)
                backend.forward_metadata.sparse_kv_lim_plan = plan
                output = forward_fused_sparse_kv_offload(
                    backend,
                    attn_q,
                    fresh[..., :512].contiguous(),
                    None,
                    layer,
                    inputs,
                    q_rope=attn_rope,
                    k_rope=fresh[..., 512:].contiguous(),
                    topk_indices=plan.source_ids,
                ).clone()
                torch.npu.synchronize()
                fresh_packed = _pack_fp8_rows(
                    fresh[..., :512].contiguous(),
                    fresh[..., 512:].contiguous(),
                ).cpu()
                if previous_fresh is not None:
                    assert not torch.equal(fresh_packed, previous_fresh)
                previous_fresh = fresh_packed
                expected_packed[phys] = fresh_packed[0]
                expected_payload[phys] = _dequantize_packed_rows(fresh_packed)[0]
                assert int(manager.lim_adapter._pre_states[0].cpu()) == (
                    expected_state
                )
                assert int(manager.lim_adapter._pre_cache_sizes[0].cpu()) == (
                    expected_cache
                )
                assert int(plan.miss_counts[0].cpu()) == expected_miss
                dense = seq_len < capacity and seq_len <= 2048
                if dense:
                    ids = torch.arange(seq_len, dtype=torch.long)
                else:
                    scores = _fp8_paged_scores(
                        idx_query[0][None],
                        idx_query_scale[0][None],
                        idx_weights[0][None],
                        key,
                        key_scale,
                        table,
                        row=0,
                        length=seq_len,
                    )
                    assert_lim_topk_matches_scores(plan.source_ids[0][None], scores)
                    row_ids = plan.source_ids[0].cpu().long()
                    mask = row_ids >= 0
                    row_ids = row_ids[mask]
                    assert torch.all(row_ids < seq_len)
                    if expected_state != -3:
                        slots = plan.device_slots[0].cpu().long()[mask]
                        resident = manager.resident_pool.device_k_buffer[0].view(
                            -1, PACKED_ROW_BYTES
                        )
                        resident_row = int(plan.resident_safe_slots[0].cpu())
                        slot_rows = torch.tensor(
                            [resident_row * capacity + int(slot) for slot in slots],
                            dtype=torch.long,
                            device=device,
                        )
                        phys_ids = mapping_row[row_ids]
                        torch.testing.assert_close(
                            resident[slot_rows].cpu(),
                            expected_packed[phys_ids],
                            rtol=0,
                            atol=0,
                        )
                    ids = row_ids
                phys_ids = mapping_row[ids]
                actual = output.cpu().float().view(1, heads, 512)[0]
                expected = reference_attention(
                    attn_q[0].cpu(),
                    attn_rope[0].cpu(),
                    expected_payload,
                    phys_ids,
                    layer.scaling,
                )
                _assert_fp8_attention_close(
                    actual, expected, f"threshold4096 seq_len={seq_len}"
                )

            step(4095, -3, 0, 0)
            step(4096, -2, capacity, capacity)
            step(4097, -1, 1, capacity)
    finally:
        cleanup_manager(manager)
