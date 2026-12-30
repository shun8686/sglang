"""A5 (arch35) HiSparse FP8 business-flow device cases (B01-B08)."""

from __future__ import annotations

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.test.ascend.sparse_kv_offload import fp8_flow_cases as cases
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=300, suite="nightly-acc-test-4-npu-a5", nightly=True)
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU required")


def test_a5_b01_short_request_threshold_and_continuous_decode():
    cases.test_a5_b01_short_request_threshold_and_continuous_decode()


def test_a5_b02_chunked_prefill_then_sparse_decode():
    cases.test_a5_b02_chunked_prefill_then_sparse_decode()


def test_a5_b03_multi_request_dynamic_lifecycle():
    cases.test_a5_b03_multi_request_dynamic_lifecycle()


def test_a5_b04_multilayer_independent_lim():
    cases.test_a5_b04_multilayer_independent_lim()


def test_a5_b05_prefill_then_dynamic_graph_replay():
    cases.test_a5_b05_prefill_then_dynamic_graph_replay()


def test_a5_b06_cache_pressure_eviction():
    cases.test_a5_b06_cache_pressure_eviction()


def test_a5_b07_repeated_slot_release_reuse():
    cases.test_a5_b07_repeated_slot_release_reuse()


def test_a5_b08_special_layouts_and_head_padding():
    cases.test_a5_b08_special_layouts_and_head_padding()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
