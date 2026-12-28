"""A5 (arch35) FP8 fused sparse KV kernel/operator device checks (K06)."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import fp8_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=80, suite="nightly-acc-test-4-npu-a5", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_fp8_operator_loaders_and_capability():
    cases.test_fp8_operator_loaders_and_capability()


def test_pack_dsa_quant_kv_cache_layout_and_dequant():
    cases.test_pack_dsa_quant_kv_cache_layout_and_dequant()


def test_fp8_lim_adapter_topk_matches_oracle():
    cases.test_fp8_lim_adapter_topk_matches_oracle()


def test_fp8_copy_sfa_manager_numeric():
    cases.test_fp8_copy_sfa_manager_numeric()


def test_fp8_lim_topk_boundary_and_ties():
    cases.test_fp8_lim_topk_boundary_and_ties()


def test_fp8_attention_error_injection_guards():
    cases.test_fp8_attention_error_injection_guards()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
