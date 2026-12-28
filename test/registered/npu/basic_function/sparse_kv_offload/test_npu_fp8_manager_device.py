"""A5 (arch35) FP8 fused sparse KV manager/prefill device checks (C03)."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import fp8_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=180, suite="nightly-acc-test-4-npu-a5", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_fp8_budget_and_bind_index_k_pool():
    cases.test_fp8_budget_and_bind_index_k_pool()


def test_fp8_manager_construction_layout():
    cases.test_fp8_manager_construction_layout()


def test_fp8_manager_decode_eager():
    cases.test_fp8_manager_decode_eager()


def test_fp8_manager_decode_graph_replay():
    cases.test_fp8_manager_decode_graph_replay()


def test_fp8_prefill_workspace_and_attention_dispatch():
    cases.test_fp8_prefill_workspace_and_attention_dispatch()


def test_fp8_prefill_attention_numeric():
    cases.test_fp8_prefill_attention_numeric()


def test_fp8_prefill_then_multistep_decode_thresholds():
    cases.test_fp8_prefill_then_multistep_decode_thresholds()


def test_fp8_decode_threshold_capacity_4096():
    cases.test_fp8_decode_threshold_capacity_4096()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
