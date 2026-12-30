"""A5 (arch35) HiSparse FP8 business-flow device cases (B01-B08).

The flows drive synthetic requests through the real production chain:
Prefill (FP8 pack -> HostKVPool publish -> workspace gather -> real FP8
prefill attention) -> Decode (per-layer real LIM select -> resident hit/miss
-> real FP8 CopySFA) -> commit -> release -> slot reuse.  Intermediate
checkpoints CP1-CP8 are asserted against independent references derived from
the original request inputs.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.attention.ascend_backend import AscendAttnBackend
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
    FP8SparseKVCacheManager,
)
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_attention import (
    forward_fused_sparse_kv_offload,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ascend.sparse_kv_offload.batch_builder import make_extend_batch
from sglang.test.ascend.sparse_kv_offload.fixtures import (
    bind_budget,
    cleanup_manager,
    make_budget,
    single_rank_parallel_context,
)
from sglang.test.ascend.sparse_kv_offload.fp8_cases import (
    FP8_INDEX_DIM,
    FP8_INDEX_HEADS,
    FP8_TOPK,
    PACKED_ROW_BYTES,
    _assert_fp8_attention_close,
    _dequantize_packed_rows,
    _expected_fp8_prefill_plan,
    _fp8_index_pool,
    _fp8_paged_scores,
    _pack_fp8_rows,
    _require_arch35,
)
from sglang.test.ascend.sparse_kv_offload.reference_attention import (
    reference_attention,
)
from sglang.test.ascend.sparse_kv_offload.reference_lim import (
    assert_lim_topk_matches_scores,
)


def _make_flow_query(batch: int, variant: int = 0, device: str = "npu"):
    half = FP8_INDEX_HEADS // 2
    if variant == 0:
        dim_a, dim_b, scale_a, scale_b = 0, 1, 2.0, 4.0
    else:
        dim_a, dim_b, scale_a, scale_b = 2, 3, 1.0, 8.0
    query_f32 = torch.zeros((batch, FP8_INDEX_HEADS, FP8_INDEX_DIM))
    query_f32[:, :half, dim_a] = 1.0
    query_f32[:, half:, dim_b] = 1.0
    query = query_f32.to(device=device).to(torch.float8_e4m3fn)
    query_scale = torch.ones((batch, FP8_INDEX_HEADS), dtype=torch.float32)
    query_scale[:, :half] = scale_a
    query_scale[:, half:] = scale_b
    query_scale = query_scale.to(device=device)
    weights = torch.full(
        (batch, FP8_INDEX_HEADS),
        1.0 / half,
        dtype=torch.bfloat16,
        device=device,
    )
    return query, query_scale, weights


def _write_scaled_pattern(
    key_f32: torch.Tensor,
    scale_f32: torch.Tensor,
    table_cpu: torch.Tensor,
    row: int,
    pattern: dict,
    *,
    variant: int = 0,
):
    """Write strictly ordered scores (no ties) for one request region.

    High tokens get distinct scales (score increasing with list order), poison
    tokens get higher distinct scores, alt tokens stay below high.  Ties are
    removed so TopK/Hit/Miss expectations are deterministic.
    """
    dim_a, dim_b = (0, 1) if variant == 0 else (2, 3)
    key_view = key_f32.view(-1, 128)
    scale_view = scale_f32.view(-1)
    high = list(pattern.get("high", []))
    alt = list(pattern.get("alt", []))
    poison = list(pattern.get("poison", []))

    def flat_indices(positions):
        pos = torch.as_tensor(positions, dtype=torch.long)
        pages = table_cpu[row, pos // 128].long()
        return pages * 128 + pos % 128

    if high:
        flat = flat_indices(high)
        key_view[flat, dim_a] = 0.0
        key_view[flat, dim_b] = 3.0
        scales = torch.linspace(4.0, 12.0, len(high), dtype=torch.float32)
        scale_view[flat] = scales
    if alt:
        flat = flat_indices(alt)
        key_view[flat, dim_a] = 16.0
        key_view[flat, dim_b] = 0.0
        scale_view[flat] = 1.0
    if poison:
        flat = flat_indices(poison)
        key_view[flat, dim_a] = 0.0
        key_view[flat, dim_b] = 16.0
        scales = torch.tensor(
            [16.0 + 0.25 * idx for idx in range(len(poison))],
            dtype=torch.float32,
        )
        scale_view[flat] = scales


def _sliding_window_topk(prefixes, extends, device="npu"):
    rows = []
    for prefix, extend in zip(prefixes, extends):
        for offset in range(extend):
            pos = prefix + offset
            if pos + 1 >= FP8_TOPK:
                row = torch.arange(
                    pos - FP8_TOPK + 1, pos + 1, dtype=torch.int32
                )
            else:
                row = torch.full((FP8_TOPK,), -1, dtype=torch.int32)
                row[: pos + 1] = torch.arange(pos + 1, dtype=torch.int32)
            rows.append(row)
    return torch.stack(rows).to(device=device)


def _sample_indices(extend: int, limit: int = 5):
    if extend <= limit:
        return list(range(extend))
    picks = {0, extend - 1, extend // 2, min(extend - 1, 127), min(extend - 1, 1023)}
    return sorted(picks)[:limit]


class FlowHarness:
    """Real-module pipeline harness for one synthetic request batch."""

    def __init__(
        self,
        *,
        layers: int = 1,
        heads: int = 8,
        copy_sfa_heads: int | None = None,
        capacity: int = 2048,
        context: int = 2176,
        num_requests: int = 1,
        prefill_workspace_tokens: int = 1024,
        seed: int = 7000,
    ):
        self.device = "npu"
        self.layers = layers
        self.heads = heads
        self.copy_sfa_heads = copy_sfa_heads or heads
        self.capacity = capacity
        self.context = context
        self.pages = context // 128
        assert self.pages * 128 == context
        self.num_requests = num_requests
        self.generator = torch.Generator().manual_seed(seed)

        self.pool = ReqToTokenPool(num_requests, context, self.device, False)
        self.mapping_by_req = {}
        self.mapping_perm_by_req = {}
        self.index_tables = {}
        for req_id in range(1, num_requests + 1):
            page_perm = torch.randperm(self.pages, generator=torch.Generator().manual_seed(seed + req_id))
            self.mapping_perm_by_req[req_id] = page_perm.long()
            self.mapping_by_req[req_id] = self._build_mapping(req_id, page_perm)
            self.pool.req_to_token[req_id, :context] = self.mapping_by_req[req_id].to(
                self.device
            )
            index_perm = torch.randperm(
                self.pages, generator=torch.Generator().manual_seed(seed + 100 + req_id)
            ).to(torch.int32)
            self.index_tables[req_id] = (req_id - 1) * self.pages + index_perm

        key_pages = num_requests * self.pages
        dummy_key = torch.zeros(
            (key_pages, 128, 1, 128),
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        self.index_pool = _fp8_index_pool(dummy_key, num_layers=layers)
        budget = make_budget(
            request_rows=self.pool.req_to_token.shape[0],
            context_len=context,
            cache_tokens=capacity,
            num_layers=layers,
            top_k=FP8_TOPK,
            copy_sfa_query_heads=self.copy_sfa_heads,
            max_query_width=1,
            kv_dtype=torch.float8_e4m3fn,
            kv_bytes_per_token=PACKED_ROW_BYTES,
            prefill_workspace_tokens=prefill_workspace_tokens,
        )
        bind_budget(budget, self.index_pool)
        self.budget = budget
        with (
            single_rank_parallel_context(),
            get_context().override_server_args(disaggregation_mode="null"),
        ):
            self.manager = FP8SparseKVCacheManager(
                self.pool, FP8_TOPK, index_k_pool=self.index_pool
            )
        self.layers_meta = [
            SimpleNamespace(
                layer_id=layer_id,
                tp_k_head_num=1,
                tp_q_head_num=heads,
                scaling=576**-0.5,
            )
            for layer_id in range(layers)
        ]
        self.backend = SimpleNamespace(
            graph_mode=False,
            device=self.device,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            sparse_kv_manager=self.manager,
            forward_metadata=SimpleNamespace(
                sparse_kv_lim_plan=None,
                sparse_kv_offload_rows=None,
                block_tables=None,
                sparse_kv_fused_prefill_plan=None,
                actual_seq_lengths_q=None,
                actual_seq_lengths_kv=None,
            ),
        )
        self.backend._forward_fp8_sparse = types.MethodType(
            AscendAttnBackend._forward_fp8_sparse, self.backend
        )

        total_host_tokens = num_requests * context
        self.expected_packed = [
            torch.zeros((total_host_tokens, PACKED_ROW_BYTES), dtype=torch.int8)
            for _ in range(layers)
        ]
        self.expected_payload = [
            torch.zeros((total_host_tokens, 576), dtype=torch.float32)
            for _ in range(layers)
        ]
        self.written = [
            torch.zeros(total_host_tokens, dtype=torch.bool) for _ in range(layers)
        ]
        self.seq_len = {req_id: 0 for req_id in range(1, num_requests + 1)}
        self.active: set[int] = set()
        self.index_configs: list[dict | None] = [None] * layers
        for layer_id in range(layers):
            self.configure_index(layer_id, {})

    # -- request / mapping lifecycle -------------------------------------
    def _build_mapping(self, req_id: int, page_perm: torch.Tensor) -> torch.Tensor:
        base_page = (req_id - 1) * self.pages
        mapping = (
            (base_page + page_perm.long())[:, None] * 128
            + torch.arange(128, dtype=torch.long)[None, :]
        ).reshape(-1)
        return mapping

    def admit(self, req_id: int, *, contiguous: bool = False):
        assert req_id not in self.active
        if contiguous:
            page_perm = torch.arange(self.pages, dtype=torch.long)
        else:
            page_perm = torch.randperm(self.pages, generator=self.generator).long()
        self.mapping_perm_by_req[req_id] = page_perm
        mapping = self._build_mapping(req_id, page_perm)
        self.mapping_by_req[req_id] = mapping
        self.pool.req_to_token[req_id, : self.context] = mapping.to(self.device)
        base = (req_id - 1) * self.context
        for layer_id in range(self.layers):
            self.written[layer_id][base : base + self.context] = False
            self.expected_packed[layer_id][base : base + self.context] = 0
            self.expected_payload[layer_id][base : base + self.context] = 0
        self.manager.resident_pool.reset_rows([req_id])
        torch.npu.synchronize()
        assert self.manager.resident_pool.last_prefix[req_id].cpu().item() == -1
        self.seq_len[req_id] = 0
        self.active.add(req_id)

    def release(self, req_id: int):
        self.manager.resident_pool.reset_rows([req_id])
        torch.npu.synchronize()
        assert self.manager.resident_pool.last_prefix[req_id].cpu().item() == -1
        self.seq_len[req_id] = 0
        self.active.discard(req_id)

    # -- index configuration ---------------------------------------------
    def _build_index_tensors(self, patterns, *, variant=0):
        table_cpu = torch.stack(
            [self.index_tables[req] for req in range(1, self.num_requests + 1)]
        )
        key_f32 = torch.full(
            (self.num_requests * self.pages, 128, 1, 128),
            -8.0,
            dtype=torch.float32,
        )
        scale_f32 = torch.ones(
            (self.num_requests * self.pages, 128, 1), dtype=torch.float32
        )
        for req_id, pattern in patterns.items():
            _write_scaled_pattern(
                key_f32,
                scale_f32,
                table_cpu,
                req_id - 1,
                pattern,
                variant=variant,
            )
        key = key_f32.to(device=self.device).to(torch.float8_e4m3fn)
        key_scale = scale_f32.to(device=self.device)
        query, query_scale, weights = _make_flow_query(
            self.num_requests, variant=variant, device=self.device
        )
        return {
            "key": key,
            "key_scale": key_scale,
            "query": query,
            "query_scale": query_scale,
            "weights": weights,
            "table_cpu": table_cpu,
            "variant": variant,
        }

    def configure_index(self, layer_id: int, patterns, *, variant: int = 0, in_place: bool = False):
        new_cfg = self._build_index_tensors(patterns, variant=variant)
        if in_place and self.index_configs[layer_id] is not None:
            old = self.index_configs[layer_id]
            for name in ("key", "key_scale", "query", "query_scale", "weights"):
                old[name].copy_(new_cfg[name])
            old["table_cpu"] = new_cfg["table_cpu"]
            old["variant"] = variant
            return
        self.index_configs[layer_id] = new_cfg

    def _table_for_batch(self, layer_id: int, req_ids):
        table_cpu = self.index_configs[layer_id]["table_cpu"]
        rows = [
            table_cpu[req_id - 1] if req_id > 0 else table_cpu[0]
            for req_id in req_ids
        ]
        return torch.stack(rows).to(self.device)

    def resident_sources(self, layer_id: int, req_id: int) -> set[int]:
        slot_pool = self.manager.resident_pool.device_slot_map[layer_id]
        slots = slot_pool[req_id, : self.context].cpu()
        return set(torch.nonzero(slots >= 0).flatten().tolist())

    # -- prefill flow -----------------------------------------------------
    def _check_pack_quality(self, kv: torch.Tensor, packed_cpu: torch.Tensor, sample_rows):
        payload = _dequantize_packed_rows(packed_cpu)
        for row in sample_rows:
            original = kv[row, 0].cpu().float()
            target_latent = original[:512]
            target_rope = original[512:]
            deq_latent = payload[row, :512]
            err = (deq_latent - target_latent).norm()
            assert (err / target_latent.norm().clamp_min(1e-6)).item() < 0.1
            assert (payload[row, 512:] - target_rope).abs().max().item() == 0.0

    def prefill(self, req_ids, prefixes, extends, *, layer_kv=None):
        for req_id, prefix in zip(req_ids, prefixes):
            assert req_id in self.active
            assert self.seq_len[req_id] == prefix
        seq_lens = [prefix + extend for prefix, extend in zip(prefixes, extends)]
        total_tokens = sum(extends)
        phys = []
        host_rows = []
        for req_id, prefix, extend, seq_len in zip(
            req_ids, prefixes, extends, seq_lens
        ):
            mapping = self.mapping_by_req[req_id]
            assert seq_len <= self.context
            phys.extend(mapping[prefix : prefix + extend].tolist())
            row_pages = self.pages
            table_row = torch.zeros(row_pages, dtype=torch.int32)
            for lp in range(row_pages):
                table_row[lp] = int(mapping[lp * 128].item()) // 128
            host_rows.append(table_row)
        host_table = torch.stack(host_rows).to(self.device)
        batch_obj = make_extend_batch(
            req_ids=list(req_ids),
            seq_lens=seq_lens,
            prefixes=list(prefixes),
            extends=list(extends),
            out_cache_loc=phys,
            device=self.device,
        )
        batch_obj.npu_dsa_token_shard_plan = None
        topk = _sliding_window_topk(prefixes, extends, self.device)
        metadata = SimpleNamespace(
            actual_seq_lengths_q=None,
            actual_seq_lengths_kv=None,
            block_tables=host_table,
            sparse_kv_fused_prefill_plan=None,
            sparse_kv_offload_rows=None,
        )
        self.backend.forward_metadata = metadata
        expected_plan = _expected_fp8_prefill_plan(
            seq_lens, host_table.cpu(), 128
        )
        records = []
        original_forward = self.backend._forward_fp8_sparse

        def recorder(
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
            records.append(
                {
                    "layer_id": layer.layer_id,
                    "ptr": packed_kv.data_ptr(),
                    "shape": tuple(packed_kv.shape),
                    "dtype": packed_kv.dtype,
                    "block_table": block_table.cpu().clone(),
                }
            )
            return original_forward(
                q_nope,
                q_pe,
                packed_kv,
                topk_indices,
                layer,
                ends,
                kv_lens,
                block_table=block_table,
                tile_size=tile_size,
            )

        self.backend._forward_fp8_sparse = recorder
        outputs = []
        try:
            for layer_idx, layer_meta in enumerate(self.layers_meta):
                if layer_kv is not None:
                    kv = layer_kv[layer_idx]
                else:
                    kv = torch.randn(
                        total_tokens, 1, 576, generator=self.generator
                    ).to(device=self.device, dtype=torch.bfloat16)
                k_nope = kv[..., :512].contiguous()
                k_rope = kv[..., 512:].contiguous()
                q = torch.randn(
                    total_tokens, self.heads, 512, generator=self.generator
                ).to(device=self.device, dtype=torch.bfloat16)
                q_rope = torch.randn(
                    total_tokens, self.heads, 64, generator=self.generator
                ).to(device=self.device, dtype=torch.bfloat16)
                out = forward_fused_sparse_kv_offload(
                    self.backend,
                    q,
                    k_nope,
                    None,
                    layer_meta,
                    batch_obj,
                    q_rope=q_rope,
                    k_rope=k_rope,
                    topk_indices=topk,
                )
                torch.npu.synchronize()

                # CP1/CP2: pack layout/dequant + exact host publication.
                packed_cpu = _pack_fp8_rows(k_nope, k_rope).cpu()
                self._check_pack_quality(
                    kv,
                    packed_cpu,
                    sample_rows=sorted({0, total_tokens - 1}),
                )
                host = self.manager.host_kv_buffer[layer_idx].view(
                    -1, PACKED_ROW_BYTES
                ).cpu()
                torch.testing.assert_close(
                    host[phys], packed_cpu, rtol=0, atol=0
                )
                phys_tensor = torch.tensor(phys, dtype=torch.long)
                self.expected_packed[layer_idx][phys_tensor] = packed_cpu
                self.expected_payload[layer_idx][phys_tensor] = _dequantize_packed_rows(
                    packed_cpu
                )
                self.written[layer_idx][phys_tensor] = True

                # CP3: sampled prefill attention vs independent reference.
                assert out.numel() == total_tokens * self.heads * 512
                actual = out.cpu().float().reshape(total_tokens, self.heads, 512)
                cursor = 0
                for row, (req_id, prefix, extend, seq_len) in enumerate(
                    zip(req_ids, prefixes, extends, seq_lens)
                ):
                    mapping = self.mapping_by_req[req_id]
                    for local in _sample_indices(extend):
                        tok = cursor + local
                        pos = prefix + local
                        ids = topk[tok].cpu().long()
                        ids = ids[ids >= 0]
                        phys_sel = mapping[ids]
                        assert self.written[layer_idx][phys_sel].all()
                        expected = reference_attention(
                            q[tok].cpu(),
                            q_rope[tok].cpu(),
                            self.expected_payload[layer_idx],
                            phys_sel,
                            layer_meta.scaling,
                        )
                        _assert_fp8_attention_close(
                            actual[tok],
                            expected,
                            f"prefill layer{layer_idx} req{req_id} pos{pos}",
                        )
                    cursor += extend
                outputs.append(out)
        finally:
            self.backend._forward_fp8_sparse = original_forward

        plan = metadata.sparse_kv_fused_prefill_plan
        assert plan is not None
        assert plan.total_pages == expected_plan["total_pages"]
        torch.testing.assert_close(
            plan.source.cpu(), expected_plan["source"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            plan.destination.cpu(), expected_plan["destination"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            plan.valid.cpu(), expected_plan["valid"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            plan.block_table.cpu(), expected_plan["block_table"], rtol=0, atol=0
        )
        assert len(records) == self.layers
        workspace = self.manager.prefill_packed
        ws_pages = workspace.shape[0] if workspace is not None else 0
        ptrs = set()
        for rec in records:
            assert rec["dtype"] == torch.float8_e4m3fn
            assert rec["shape"] == (
                expected_plan["total_pages"],
                128,
                1,
                PACKED_ROW_BYTES,
            )
            torch.testing.assert_close(
                rec["block_table"], expected_plan["block_table"], rtol=0, atol=0
            )
            if expected_plan["total_pages"] <= ws_pages:
                assert rec["ptr"] == workspace.data_ptr()
            else:
                assert rec["ptr"] != workspace.data_ptr()
            ptrs.add(rec["ptr"] if expected_plan["total_pages"] <= ws_pages else -1)
        assert len(ptrs) == 1
        for layer_idx in range(self.layers):
            assert (
                self.manager.resident_pool.short_resident_end[
                    layer_idx, list(req_ids)
                ]
                .cpu()
                .tolist()
                == [-1] * len(req_ids)
            )
        for req_id, seq_len in zip(req_ids, seq_lens):
            self.seq_len[req_id] = seq_len
        return outputs

    # -- decode flow ------------------------------------------------------
    def decode(
        self,
        req_ids,
        *,
        expect=None,
        layer_kv=None,
        attn_q=None,
        attn_rope=None,
        update_seq_len: bool = True,
    ):
        batch = len(req_ids)
        seq_lens_new, positions, phys_locs = [], [], []
        for req_id in req_ids:
            if req_id > 0:
                assert req_id in self.active
                pos = self.seq_len[req_id]
                new_len = pos + 1
                assert new_len <= self.context
                positions.append(pos)
                seq_lens_new.append(new_len)
                phys_locs.append(int(self.mapping_by_req[req_id][pos].item()))
            else:
                positions.append(0)
                seq_lens_new.append(0)
                phys_locs.append(-1)
        inputs = SimpleNamespace(
            batch_size=batch,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor(
                req_ids, dtype=torch.int32, device=self.device
            ),
            seq_lens=torch.tensor(
                seq_lens_new, dtype=torch.int32, device=self.device
            ),
            seq_lens_cpu=torch.tensor(seq_lens_new, dtype=torch.int32),
            positions=torch.tensor(
                positions, dtype=torch.int64, device=self.device
            ),
            out_cache_loc=torch.tensor(
                phys_locs, dtype=torch.int64, device=self.device
            ),
            spec_info=None,
        )
        metadata = SimpleNamespace(
            sparse_kv_lim_plan=None,
            sparse_kv_offload_rows=None,
        )
        self.backend.forward_metadata = metadata
        layer_results = []
        for layer_idx, layer_meta in enumerate(self.layers_meta):
            cfg = self.index_configs[layer_idx]
            block_table = self._table_for_batch(layer_idx, req_ids)
            reuse = metadata.sparse_kv_lim_plan is not None
            query = cfg["query"][0:1].repeat(batch, 1, 1)
            query_scale = cfg["query_scale"][0:1].repeat(batch, 1)
            weights = cfg["weights"][0:1].repeat(batch, 1)
            plan = self.manager.lim_adapter.select(
                query=query,
                weights=weights,
                key=cfg["key"],
                block_table=block_table,
                forward_batch=inputs,
                slot_pool=self.manager.resident_pool.device_slot_map[layer_idx],
                reuse_metadata=reuse,
                query_scale=query_scale,
                key_scale=cfg["key_scale"],
            )
            self.manager.prepare_copy_sfa_plan(plan)
            metadata.sparse_kv_lim_plan = plan

            if layer_kv is not None:
                kv = layer_kv[layer_idx]
            else:
                kv = torch.randn(
                    batch, 1, 576, generator=self.generator
                ).to(device=self.device, dtype=torch.bfloat16)
            if attn_q is not None:
                q = attn_q[layer_idx]
                q_rope = attn_rope[layer_idx]
            else:
                q = torch.randn(
                    batch, self.heads, 512, generator=self.generator
                ).to(device=self.device, dtype=torch.bfloat16)
                q_rope = torch.randn(
                    batch, self.heads, 64, generator=self.generator
                ).to(device=self.device, dtype=torch.bfloat16)
            out = forward_fused_sparse_kv_offload(
                self.backend,
                q,
                kv[..., :512].contiguous(),
                None,
                layer_meta,
                inputs,
                q_rope=q_rope,
                k_rope=kv[..., 512:].contiguous(),
                topk_indices=plan.source_ids,
            ).clone()
            torch.npu.synchronize()

            packed_cpu = _pack_fp8_rows(
                kv[..., :512].contiguous(), kv[..., 512:].contiguous()
            ).cpu()
            host = self.manager.host_kv_buffer[layer_idx].view(
                -1, PACKED_ROW_BYTES
            ).cpu()
            for row, req_id in enumerate(req_ids):
                if req_id <= 0:
                    continue
                phys = phys_locs[row]
                torch.testing.assert_close(
                    host[phys], packed_cpu[row], rtol=0, atol=0
                )
                self.expected_packed[layer_idx][phys] = packed_cpu[row]
                self.expected_payload[layer_idx][phys] = _dequantize_packed_rows(
                    packed_cpu[row : row + 1]
                )[0]
                self.written[layer_idx][phys] = True

            states = self.manager.lim_adapter._pre_states[:batch].cpu().tolist()
            caches = (
                self.manager.lim_adapter._pre_cache_sizes[:batch].cpu().tolist()
            )
            misses = plan.miss_counts[:batch].cpu().tolist()
            assert out.numel() == batch * self.heads * 512
            actual_all = out.cpu().float().reshape(batch, self.heads, 512)
            for row, req_id in enumerate(req_ids):
                active = req_id > 0
                assert bool(plan.valid_rows[row].cpu()) == active
                if not active:
                    assert not bool(plan.sparse_rows[row].cpu())
                    assert torch.count_nonzero(actual_all[row]) == 0
                    continue
                if expect is not None and expect[row] is not None:
                    exp = expect[row]
                    assert states[row] == exp["state"]
                    assert caches[row] == exp["cache"]
                    if isinstance(exp["miss"], tuple):
                        assert misses[row] in exp["miss"]
                    else:
                        assert misses[row] == exp["miss"]
                new_len = seq_lens_new[row]
                mapping = self.mapping_by_req[req_id]
                state = states[row]
                full_visible = new_len < self.capacity and new_len <= 2048
                if not full_visible:
                    scores = _fp8_paged_scores(
                        query[row][None],
                        query_scale[row][None],
                        weights[row][None],
                        cfg["key"],
                        cfg["key_scale"],
                        block_table,
                        row=row,
                        length=new_len,
                    )
                    assert_lim_topk_matches_scores(
                        plan.source_ids[row][None], scores
                    )
                if state in (-1, -2):
                    resident = self.manager.resident_pool.device_k_buffer[
                        layer_idx
                    ].view(-1, PACKED_ROW_BYTES)
                    resident_row = int(plan.resident_safe_slots[row].cpu())
                    miss_count = misses[row]
                    if miss_count > 0:
                        msrc = plan.miss_sources[row, :miss_count].cpu().long()
                        mslot = plan.miss_slots[row, :miss_count].cpu().long()
                        phys_m = mapping[msrc]
                        assert self.written[layer_idx][phys_m].all()
                        slot_rows = torch.tensor(
                            [
                                resident_row * self.capacity + int(slot)
                                for slot in mslot
                            ],
                            dtype=torch.long,
                            device=self.device,
                        )
                        torch.testing.assert_close(
                            resident[slot_rows].cpu(),
                            self.expected_packed[layer_idx][phys_m],
                            rtol=0,
                            atol=0,
                        )
                    mask = plan.source_ids[row].cpu().long() >= 0
                    srcs = plan.source_ids[row].cpu().long()[mask]
                    slots = plan.device_slots[row].cpu().long()[mask]
                    phys_src = mapping[srcs]
                    assert self.written[layer_idx][phys_src].all()
                    slot_rows = torch.tensor(
                        [resident_row * self.capacity + int(slot) for slot in slots],
                        dtype=torch.long,
                        device=self.device,
                    )
                    torch.testing.assert_close(
                        resident[slot_rows].cpu(),
                        self.expected_packed[layer_idx][phys_src],
                        rtol=0,
                        atol=0,
                    )
                    ids = srcs
                else:
                    if full_visible:
                        ids = torch.arange(new_len, dtype=torch.long)
                    else:
                        ids = plan.source_ids[row].cpu().long()
                        ids = ids[ids >= 0]
                phys_sel = mapping[ids]
                assert self.written[layer_idx][phys_sel].all()
                expected = reference_attention(
                    q[row].cpu(),
                    q_rope[row].cpu(),
                    self.expected_payload[layer_idx],
                    phys_sel,
                    layer_meta.scaling,
                )
                _assert_fp8_attention_close(
                    actual_all[row],
                    expected,
                    f"decode layer{layer_idx} req{req_id} len{new_len}",
                )
            layer_results.append(
                {
                    "plan": plan,
                    "out": out,
                    "states": states,
                    "caches": caches,
                    "misses": misses,
                }
            )

        if update_seq_len:
            for req_id in req_ids:
                if req_id > 0:
                    self.seq_len[req_id] += 1
        return layer_results

    def close(self):
        cleanup_manager(self.manager)


def test_a5_b01_short_request_threshold_and_continuous_decode():
    """A5-B01: prefill 2046/4094 -> dense/cold/warm -> 16 continuous decodes."""
    _require_arch35()
    torch.npu.set_device(0)
    configs = [
        {
            "capacity": 2048,
            "context": 2176,
            "prefill_len": 2046,
            "high": list(range(1, 2049)),
            "alt": [0],
            "poison": list(range(2049, 2176)),
        },
        {
            "capacity": 4096,
            "context": 4224,
            "prefill_len": 4094,
            "high": list(range(2049, 4097)),
            "alt": list(range(2048)),
            "poison": list(range(4097, 4224)),
        },
    ]
    for cfg in configs:
        capacity = cfg["capacity"]
        h = FlowHarness(
            layers=1,
            heads=8,
            capacity=capacity,
            context=cfg["context"],
            num_requests=1,
            prefill_workspace_tokens=cfg["context"],
            seed=7100 + capacity,
        )
        try:
            h.configure_index(
                0,
                {1: {"high": cfg["high"], "alt": cfg["alt"], "poison": cfg["poison"]}},
            )
            h.admit(1)
            h.prefill([1], [0], [cfg["prefill_len"]])
            for state, miss, cache in (
                (-3, 0, 0),
                (-2, capacity, capacity),
                (-1, 1, capacity),
            ):
                h.decode([1], expect=[{"state": state, "miss": miss, "cache": cache}])
            for _ in range(16):
                h.decode(
                    [1],
                    expect=[{"state": -1, "miss": 1, "cache": capacity}],
                )
            assert h.seq_len[1] == capacity + 17
            h.release(1)
            assert h.resident_sources(0, 1) == set()
        finally:
            h.close()


def test_a5_b02_chunked_prefill_then_sparse_decode():
    """A5-B02: 2048+2048+129 chunked prefill -> 32 sparse decode steps."""
    _require_arch35()
    torch.npu.set_device(0)
    capacity, context = 4096, 4352
    h = FlowHarness(
        layers=1,
        heads=8,
        capacity=capacity,
        context=context,
        num_requests=1,
        prefill_workspace_tokens=context,
        seed=7200,
    )
    try:
        h.configure_index(
            0,
            {
                1: {
                    "high": list(range(context - 128 - 2048, context - 128)),
                    "alt": list(range(context - 128 - 2048)),
                    "poison": list(range(context - 128, context)),
                }
            },
        )
        h.admit(1)
        for prefix, extend in ((0, 2048), (2048, 2048), (4096, 129)):
            h.prefill([1], [prefix], [extend])
        assert h.seq_len[1] == 4225
        h.decode(
            [1],
            expect=[{"state": -2, "miss": capacity, "cache": capacity}],
        )
        for _ in range(31):
            h.decode(
                [1],
                expect=[{"state": -1, "miss": 1, "cache": capacity}],
            )
        assert h.seq_len[1] == 4257
        h.release(1)
        assert h.resident_sources(0, 1) == set()
    finally:
        h.close()


def test_a5_b03_multi_request_dynamic_lifecycle():
    """A5-B03: dense/sparse mixed batch, join/leave, release and slot reuse."""
    _require_arch35()
    torch.npu.set_device(0)
    capacity, context = 2048, 4352
    h = FlowHarness(
        layers=1,
        heads=8,
        capacity=capacity,
        context=context,
        num_requests=2,
        prefill_workspace_tokens=context,
        seed=7300,
    )
    try:
        long_pattern = {
            "high": list(range(context - 128 - 2048, context - 128)),
            "alt": list(range(context - 128 - 2048)),
            "poison": list(range(context - 128, context)),
        }
        short_pattern = {}
        c_pattern = {
            "high": list(range(2048)),
            "alt": [],
            "poison": list(range(2048, context)),
        }
        h.configure_index(0, {1: short_pattern, 2: long_pattern})
        h.admit(1)
        h.admit(2)
        # T1: A prefill 128, B prefill 4225
        h.prefill([1], [0], [128])
        h.prefill([2], [0], [4225])
        # T2: mixed dense/sparse batch
        h.decode(
            [1, 2],
            expect=[
                {"state": -3, "miss": 0, "cache": 0},
                {"state": -2, "miss": capacity, "cache": capacity},
            ],
        )
        # T3: release A, B survives and decodes warm
        h.release(1)
        assert h.resident_sources(0, 1) == set()
        h.decode(
            [2],
            expect=[{"state": -1, "miss": 1, "cache": capacity}],
        )
        # T4: C reuses slot 1 and prefills 2047
        h.admit(1)
        h.prefill([1], [0], [2047])
        h.configure_index(0, {1: c_pattern, 2: long_pattern})
        # T5: reordered batch [B, C], both active with different states
        h.decode(
            [2, 1],
            expect=[
                {"state": -1, "miss": 1, "cache": capacity},
                {"state": -2, "miss": capacity, "cache": capacity},
            ],
        )
        # T6: release B, C warm decode
        h.release(2)
        assert h.resident_sources(0, 2) == set()
        h.decode(
            [1],
            expect=[{"state": -1, "miss": 1, "cache": capacity}],
        )
        # T7: release C
        h.release(1)
        assert h.resident_sources(0, 1) == set()
    finally:
        h.close()


def test_a5_b04_multilayer_independent_lim():
    """A5-B04: two layers with independent index keys/scales/queries/TopK."""
    _require_arch35()
    torch.npu.set_device(0)
    capacity, context = 2048, 2176
    h = FlowHarness(
        layers=2,
        heads=8,
        capacity=capacity,
        context=context,
        num_requests=1,
        prefill_workspace_tokens=context,
        seed=7400,
    )
    try:
        layer0_pattern = {
            "high": list(range(1, 2049)),
            "alt": [0],
            "poison": list(range(2049, context)),
        }
        layer1_pattern = {
            "high": list(range(2048)),
            "alt": [],
            "poison": list(range(2048, context)),
        }
        h.configure_index(0, {1: layer0_pattern}, variant=0)
        h.configure_index(1, {1: layer1_pattern}, variant=1)
        h.admit(1)
        # Real two-layer prefill
        prefill_kv = [
            torch.randn(2048, 1, 576, generator=h.generator).to(
                device=h.device, dtype=torch.bfloat16
            )
            for _ in range(2)
        ]
        h.prefill([1], [0], [2048], layer_kv=prefill_kv)
        # Four continuous decode steps with per-layer KV
        for step in range(4):
            layer_kv = [
                torch.randn(1, 1, 576, generator=h.generator).to(
                    device=h.device, dtype=torch.bfloat16
                )
                for _ in range(2)
            ]
            expect = (
                {"state": -2, "miss": capacity, "cache": capacity}
                if step == 0
                else {"state": -1, "miss": 1, "cache": capacity}
            )
            h.decode([1], expect=[expect, expect], layer_kv=layer_kv)
        h.release(1)
        assert h.resident_sources(0, 1) == set()
        assert h.resident_sources(1, 1) == set()
    finally:
        h.close()


def test_a5_b05_prefill_then_dynamic_graph_replay():
    """A5-B05: real prefill -> NPUGraph capture -> dynamic replays/release/reuse."""
    _require_arch35()
    torch.npu.set_device(0)
    torch.manual_seed(7500)
    capacity, context = 2048, 4352
    h = FlowHarness(
        layers=1,
        heads=8,
        capacity=capacity,
        context=context,
        num_requests=2,
        prefill_workspace_tokens=context,
        seed=7501,
    )
    try:
        pattern1 = {
            "high": list(range(1, 2049)),
            "alt": [0],
            "poison": list(range(2049, context)),
        }
        h.configure_index(0, {1: pattern1})
        h.admit(1)
        h.prefill([1], [0], [2048])

        req_ids = torch.zeros(2, dtype=torch.int32, device=h.device)
        seq_lens_t = torch.zeros(2, dtype=torch.int32, device=h.device)
        positions_t = torch.zeros(2, dtype=torch.int64, device=h.device)
        out_loc_t = torch.zeros(2, dtype=torch.int64, device=h.device)
        block_table = torch.zeros(
            (2, h.pages), dtype=torch.int32, device=h.device
        )
        inputs = SimpleNamespace(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=req_ids,
            seq_lens=seq_lens_t,
            seq_lens_cpu=torch.zeros(2, dtype=torch.int32),
            positions=positions_t,
            out_cache_loc=out_loc_t,
            spec_info=None,
        )
        attn_q = torch.randn(
            2, h.heads, 512, generator=h.generator
        ).to(device=h.device, dtype=torch.bfloat16)
        attn_rope = torch.randn(
            2, h.heads, 64, generator=h.generator
        ).to(device=h.device, dtype=torch.bfloat16)
        fresh = torch.zeros(
            (2, 1, 576), dtype=torch.bfloat16, device=h.device
        )
        metadata = SimpleNamespace(
            sparse_kv_lim_plan=None, sparse_kv_offload_rows=None
        )
        h.backend.forward_metadata = metadata
        cfg = h.index_configs[0]

        def run():
            plan = h.manager.lim_adapter.select(
                query=cfg["query"],
                weights=cfg["weights"],
                key=cfg["key"],
                block_table=block_table,
                forward_batch=inputs,
                slot_pool=h.manager.resident_pool.device_slot_map[0],
                reuse_metadata=False,
                query_scale=cfg["query_scale"],
                key_scale=cfg["key_scale"],
            )
            h.manager.prepare_copy_sfa_plan(plan)
            metadata.sparse_kv_lim_plan = plan
            out = forward_fused_sparse_kv_offload(
                h.backend,
                attn_q,
                fresh[..., :512].contiguous(),
                None,
                h.layers_meta[0],
                inputs,
                q_rope=attn_rope,
                k_rope=fresh[..., 512:].contiguous(),
                topk_indices=plan.source_ids,
            ).clone()
            return plan, out

        def set_inputs(entries):
            for row, entry in enumerate(entries):
                if entry is None:
                    req_ids[row] = 0
                    seq_lens_t[row] = 0
                    positions_t[row] = 0
                    out_loc_t[row] = -1
                    block_table[row].copy_(cfg["table_cpu"][0].to(h.device))
                else:
                    req_id, pos = entry
                    req_ids[row] = req_id
                    seq_lens_t[row] = pos + 1
                    positions_t[row] = pos
                    out_loc_t[row] = int(h.mapping_by_req[req_id][pos].item())
                    block_table[row].copy_(
                        cfg["table_cpu"][req_id - 1].to(h.device)
                    )

        def randomize_fresh(entries):
            for row, entry in enumerate(entries):
                if entry is None:
                    fresh[row].zero_()
                else:
                    values = torch.randn(
                        1, 1, 576, generator=h.generator
                    ).to(device=h.device, dtype=torch.bfloat16)
                    fresh[row].copy_(values[0])

        def check_replay(plan, out, entries, resident_before, expected_states):
            torch.npu.synchronize()
            out_actual = out.cpu().float().reshape(2, h.heads, 512)
            states = h.manager.lim_adapter._pre_states[:2].cpu().tolist()
            caches = h.manager.lim_adapter._pre_cache_sizes[:2].cpu().tolist()
            misses = plan.miss_counts[:2].cpu().tolist()
            for row, entry in enumerate(entries):
                if entry is None:
                    continue
                req_id, pos = entry
                mapping = h.mapping_by_req[req_id]
                phys = int(mapping[pos].item())
                fvals = fresh[row : row + 1]
                packed_cpu = _pack_fp8_rows(
                    fvals[..., :512].contiguous(),
                    fvals[..., 512:].contiguous(),
                ).cpu()
                host = h.manager.host_kv_buffer[0].view(-1, PACKED_ROW_BYTES).cpu()
                torch.testing.assert_close(
                    host[phys], packed_cpu[0], rtol=0, atol=0
                )
                h.expected_packed[0][phys] = packed_cpu[0]
                h.expected_payload[0][phys] = _dequantize_packed_rows(packed_cpu)[0]
                h.written[0][phys] = True
            for row, entry in enumerate(entries):
                active = entry is not None
                assert bool(plan.valid_rows[row].cpu()) == active
                if not active:
                    assert not bool(plan.sparse_rows[row].cpu())
                    assert torch.count_nonzero(out_actual[row]) == 0
                    continue
                req_id, pos = entry
                new_len = pos + 1
                mapping = h.mapping_by_req[req_id]
                state = states[row]
                assert state == expected_states[row]
                full_visible = new_len < capacity and new_len <= 2048
                cached_cfg = h.index_configs[0]
                if not full_visible:
                    scores = _fp8_paged_scores(
                        cached_cfg["query"][row][None],
                        cached_cfg["query_scale"][row][None],
                        cached_cfg["weights"][row][None],
                        cached_cfg["key"],
                        cached_cfg["key_scale"],
                        block_table,
                        row=row,
                        length=new_len,
                    )
                    assert_lim_topk_matches_scores(
                        plan.source_ids[row][None], scores
                    )
                if state == -3:
                    assert caches[row] == 0
                    assert misses[row] == 0
                    ids = torch.arange(new_len, dtype=torch.long)
                else:
                    assert caches[row] == capacity
                    mask = plan.source_ids[row].cpu().long() >= 0
                    srcs = plan.source_ids[row].cpu().long()[mask]
                    selected = set(srcs.tolist())
                    if state == -2:
                        assert misses[row] == capacity
                    else:
                        assert misses[row] == len(
                            selected - resident_before.get(req_id, set())
                        )
                    resident = h.manager.resident_pool.device_k_buffer[0].view(
                        -1, PACKED_ROW_BYTES
                    )
                    resident_row = int(plan.resident_safe_slots[row].cpu())
                    if misses[row] > 0:
                        msrc = plan.miss_sources[row, : misses[row]].cpu().long()
                        mslot = plan.miss_slots[row, : misses[row]].cpu().long()
                        phys_m = mapping[msrc]
                        assert h.written[0][phys_m].all()
                        slot_rows = torch.tensor(
                            [resident_row * capacity + int(s) for s in mslot],
                            dtype=torch.long,
                            device=h.device,
                        )
                        torch.testing.assert_close(
                            resident[slot_rows].cpu(),
                            h.expected_packed[0][phys_m],
                            rtol=0,
                            atol=0,
                        )
                    slots = plan.device_slots[row].cpu().long()[mask]
                    phys_src = mapping[srcs]
                    assert h.written[0][phys_src].all()
                    slot_rows = torch.tensor(
                        [resident_row * capacity + int(s) for s in slots],
                        dtype=torch.long,
                        device=h.device,
                    )
                    torch.testing.assert_close(
                        resident[slot_rows].cpu(),
                        h.expected_packed[0][phys_src],
                        rtol=0,
                        atol=0,
                    )
                    ids = srcs
                phys_sel = mapping[ids]
                assert h.written[0][phys_sel].all()
                expected = reference_attention(
                    attn_q[row].cpu(),
                    attn_rope[row].cpu(),
                    h.expected_payload[0],
                    phys_sel,
                    h.layers_meta[0].scaling,
                )
                _assert_fp8_attention_close(
                    out_actual[row],
                    expected,
                    f"graph row{row} req{req_id} len{new_len}",
                )

        # Warm up and capture a padding-only graph.
        set_inputs([None, None])
        randomize_fresh([None, None])
        run()
        torch.npu.synchronize()
        captured = torch.npu.NPUGraph()
        with torch.npu.graph(captured):
            plan, out = run()
        h.manager.resident_pool.reset_rows([1, 2])
        torch.npu.synchronize()

        def replay(entries, expected_states):
            resident_before = {
                req_id: h.resident_sources(0, req_id)
                for req_id, _ in (e for e in entries if e is not None)
            }
            set_inputs(entries)
            randomize_fresh(entries)
            captured.replay()
            check_replay(plan, out, entries, resident_before, expected_states)
            for entry in entries:
                if entry is not None:
                    req_id, pos = entry
                    h.seq_len[req_id] = pos + 1

        # R1 cold, R2 warm.
        replay([(1, 2048), None], [-2, None])
        replay([(1, 2049), None], [-1, None])
        # R3 dynamic query/scale change: select old alt token 0 + current.
        changed = {
            "high": list(range(2, 2049)) + [0],
            "alt": [],
            "poison": [2050],
        }
        h.configure_index(0, {1: changed}, in_place=True)
        replay([(1, 2050), None], [-1, None])
        # R4 padding row isolation.
        replay([(1, 2051), None], [-1, None])
        # R5 active request moved to batch row 1.
        replay([None, (1, 2052)], [None, -1])
        # Release and reuse: new request 2 prefilled, replay same graph.
        h.release(1)
        h.admit(2)
        h.configure_index(0, {2: pattern1}, in_place=True)
        h.prefill([2], [0], [2048])
        replay([(2, 2048), None], [-2, None])
        h.release(2)
        assert h.resident_sources(0, 2) == set()
    finally:
        h.close()


def test_a5_b06_cache_pressure_eviction():
    """A5-B06: prefill 8192 -> repeated selection sets -> evict/reload."""
    _require_arch35()
    torch.npu.set_device(0)
    capacity, context = 4096, 8320
    h = FlowHarness(
        layers=1,
        heads=8,
        capacity=capacity,
        context=context,
        num_requests=1,
        prefill_workspace_tokens=context,
        seed=7600,
    )
    try:
        h.admit(1)
        for prefix in (0, 2048, 4096, 6144):
            h.prefill([1], [prefix], [2048])
        assert h.seq_len[1] == 8192
        ever_resident: set[int] = set()

        # Step 1: cold fill with selection set A.
        pattern_a = {"high": list(range(2048)), "alt": [], "poison": list(range(8192, context))}
        h.configure_index(0, {1: pattern_a})
        h.decode([1], expect=[{"state": -2, "miss": capacity, "cache": capacity}])
        resident = h.resident_sources(0, 1)
        assert len(resident) == capacity
        ever_resident |= resident

        # Steps 2/3: force all-miss warm selections (sets B/C) outside resident.
        for _ in range(2):
            before = h.resident_sources(0, 1)
            pos = h.seq_len[1]
            new_len = pos + 1
            candidates = sorted(set(range(new_len)) - before - {pos})
            high = [pos] + candidates[: FP8_TOPK - 1]
            assert len(high) == FP8_TOPK
            assert not (set(high) & before)
            h.configure_index(0, {1: {"high": high, "alt": [], "poison": []}})
            h.decode(
                [1],
                expect=[
                    {"state": -1, "miss": FP8_TOPK, "cache": capacity}
                ],
            )
            resident = h.resident_sources(0, 1)
            assert len(resident) == capacity
            ever_resident |= resident

        # Step 4: re-select tokens evicted earlier (guaranteed reload).
        before = h.resident_sources(0, 1)
        evicted = sorted(ever_resident - before)
        assert evicted, "expected cache eviction from repeated all-miss sets"
        pos = h.seq_len[1]
        new_len = pos + 1
        extra = sorted(set(range(new_len)) - before - set(evicted) - {pos})
        high = evicted[: FP8_TOPK - 1] + extra
        if pos not in high:
            high = [pos] + high[: FP8_TOPK - 1]
        else:
            high = high[:FP8_TOPK]
        assert len(high) == FP8_TOPK
        assert not (set(high) & before)
        assert set(high) & set(evicted)
        h.configure_index(0, {1: {"high": high, "alt": [], "poison": []}})
        h.decode(
            [1],
            expect=[{"state": -1, "miss": FP8_TOPK, "cache": capacity}],
        )
        resident = h.resident_sources(0, 1)
        assert len(resident) == capacity
        h.release(1)
        assert h.resident_sources(0, 1) == set()
    finally:
        h.close()


def test_a5_b07_repeated_slot_release_reuse():
    """A5-B07: ten rounds of prefill -> decode -> release on the same slot."""
    _require_arch35()
    torch.npu.set_device(0)
    capacity, context = 2048, 2176
    h = FlowHarness(
        layers=1,
        heads=8,
        capacity=capacity,
        context=context,
        num_requests=1,
        prefill_workspace_tokens=context,
        seed=7700,
    )
    try:
        pattern = {
            "high": list(range(1, 2049)),
            "alt": [0],
            "poison": list(range(2049, context)),
        }
        h.configure_index(0, {1: pattern})
        previous_payload = None
        previous_mapping = None
        for round_idx in range(10):
            h.admit(1, contiguous=(round_idx % 2 == 0))
            assert not h.written[0][:context].any()
            h.prefill([1], [0], [1024])
            h.prefill([1], [1024], [1024])
            mapping = h.mapping_by_req[1]
            payload_sample = h.expected_payload[0][mapping[:128]].clone()
            assert h.written[0][mapping[:2048]].all()
            if previous_payload is not None:
                assert not torch.allclose(
                    payload_sample, previous_payload, atol=0.5
                )
                assert not torch.equal(mapping, previous_mapping)
            previous_payload = payload_sample
            previous_mapping = mapping.clone()
            h.decode(
                [1],
                expect=[
                    {"state": -2, "miss": capacity, "cache": capacity}
                ],
            )
            h.decode(
                [1],
                expect=[{"state": -1, "miss": 1, "cache": capacity}],
            )
            h.release(1)
            assert h.resident_sources(0, 1) == set()
            assert h.manager.resident_pool.last_prefix[1].cpu().item() == -1
    finally:
        h.close()


def _special_kv(tokens: int, generator: torch.Generator, device: str):
    latent = torch.cat(
        [
            torch.randn(tokens, 1, 128, generator=generator, dtype=torch.float32)
            * magnitude
            for magnitude in (1.0, 64.0, 0.01, 8.0)
        ],
        dim=-1,
    ).to(dtype=torch.bfloat16)
    rope = torch.randn(
        tokens, 1, 64, generator=generator, dtype=torch.float32
    ).to(dtype=torch.bfloat16)
    return torch.cat((latent, rope), dim=-1).to(device=device)


def test_a5_b08_special_layouts_and_head_padding():
    """A5-B08: head padding combos, extreme/tiny/tile KV, dynamic scale flip."""
    _require_arch35()
    torch.npu.set_device(0)
    capacity, context = 2048, 2176
    combos = ((4, 8), (8, 8), (12, 16), (24, 32))
    for idx, (attn_heads, padded_heads) in enumerate(combos):
        h = FlowHarness(
            layers=1,
            heads=attn_heads,
            copy_sfa_heads=padded_heads,
            capacity=capacity,
            context=context,
            num_requests=1,
            prefill_workspace_tokens=context,
            seed=8000 + idx,
        )
        try:
            variant = 0 if idx % 2 == 0 else 1
            pattern = {
                "high": list(range(1, 2049)),
                "alt": [0],
                "poison": list(range(2049, context)),
            }
            h.configure_index(0, {1: pattern}, variant=variant)
            h.admit(1)
            prefill_kv = _special_kv(2046, h.generator, h.device)
            h.prefill([1], [0], [2046], layer_kv=[prefill_kv])
            h.decode(
                [1],
                expect=[{"state": -3, "miss": 0, "cache": 0}],
                layer_kv=[_special_kv(1, h.generator, h.device)],
            )
            h.decode(
                [1],
                expect=[{"state": -2, "miss": capacity, "cache": capacity}],
                layer_kv=[_special_kv(1, h.generator, h.device)],
            )
            h.decode(
                [1],
                expect=[{"state": -1, "miss": 1, "cache": capacity}],
                layer_kv=[_special_kv(1, h.generator, h.device)],
            )
            # Dynamic scale flip: old alt token 0 and current 2049 enter TopK.
            flipped = {
                "high": [0] + list(range(1, 2047)) + [2049],
                "alt": [2047, 2048],
                "poison": [],
            }
            assert len(flipped["high"]) == FP8_TOPK
            h.configure_index(0, {1: flipped}, variant=variant)
            before = h.resident_sources(0, 1)
            expected_miss = len({0, 2049} - before)
            h.decode(
                [1],
                expect=[
                    {
                        "state": -1,
                        "miss": expected_miss,
                        "cache": capacity,
                    }
                ],
                layer_kv=[_special_kv(1, h.generator, h.device)],
            )
            h.release(1)
            assert h.resident_sources(0, 1) == set()
        finally:
            h.close()
