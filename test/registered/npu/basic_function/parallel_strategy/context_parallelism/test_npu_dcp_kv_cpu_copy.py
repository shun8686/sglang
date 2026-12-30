"""DCP KV 池 CPU 拷贝/写回往返（NPU 串联，不跑模型）。

随机 KV 写入池，拷贝到 CPU 内存读回；覆盖成哨兵值后写回，再读回。
判据：读回的内容等于本 rank 负责的位置；写回后与换出前逐元素相同。
"""

import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ascend.context_parallelism.server_runner import (
    Checker,
    visible_device_index,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="nightly-test-2-npu-a3", nightly=True)

NAME = "dcp_kv_cpu_copy"
KV_LORA = 512
ROPE = 64
LAYERS = 2
SIZE = 64
LENGTH = 8


class TestNPUDcpKvCpuCopy(DcpGreyboxMixin, CustomTestCase):
    def test_kv_cpu_copy_roundtrip(self):
        cfg = self._load_config()
        cards = [c.strip() for c in str(cfg.get("cards", "")).split(",") if c.strip()]
        if len(cards) < 2:
            self.skipTest("DCP KV CPU copy roundtrip needs two NPU cards")
        c = int(
            cfg.get(
                "kv_cpu_copy_dcp_size",
                cfg.get("hicache_dcp_size", cfg.get("g4_dcp_size", 2)),
            )
        )

        import torch
        import torch_npu  # noqa: F401
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.runtime_context import get_parallel

        previous_device = torch.npu.current_device()
        try:
            for rank, card in enumerate(cards[:2]):
                with self.subTest(dcp_rank=rank, card=card):
                    torch.npu.set_device(visible_device_index(card))
                    checker = Checker(f"{NAME}-rank{rank}", cfg["work_dir"])
                    torch.manual_seed(1234)
                    with get_parallel().override(
                        tp_size=c,
                        attn_tp_size=c,
                        dcp_size=c,
                        attn_dcp_size=c,
                        dcp_enabled=True,
                        attn_dcp_rank=rank,
                    ):
                        pool = MLATokenToKVPool(
                            size=SIZE,
                            page_size=1,
                            dtype=torch.bfloat16,
                            kv_lora_rank=KV_LORA,
                            qk_rope_head_dim=ROPE,
                            layer_num=LAYERS,
                            device="npu",
                            enable_memory_saver=False,
                        )
                        loc = torch.arange(0, LENGTH, device=pool.device)
                        k_nope = torch.randn(
                            LENGTH, KV_LORA, dtype=torch.bfloat16, device=pool.device
                        )
                        k_rope = torch.randn(
                            LENGTH, ROPE, dtype=torch.bfloat16, device=pool.device
                        )
                        for layer_id in range(LAYERS):
                            pool.set_mla_kv_buffer(
                                None, loc, k_nope, k_rope, layer_id_override=layer_id
                            )

                        saved = pool.get_cpu_copy(loc)
                        expected = torch.cat(
                            [k_nope[rank::c], k_rope[rank::c]], dim=-1
                        ).cpu()
                        checker.check(
                            "读回的内容等于本 rank 负责的位置",
                            all(torch.equal(saved[l][0], expected) for l in range(LAYERS)),
                            f"实际 shape {tuple(saved[0][0].shape)}，"
                            f"期望 {tuple(expected.shape)}",
                        )

                        junk_nope = torch.full_like(k_nope, 7.0)
                        junk_rope = torch.full_like(k_rope, 7.0)
                        for layer_id in range(LAYERS):
                            pool.set_mla_kv_buffer(
                                None,
                                loc,
                                junk_nope,
                                junk_rope,
                                layer_id_override=layer_id,
                            )
                        after_junk = pool.get_cpu_copy(loc)
                        checker.check(
                            "覆盖后读回的不是原来的内容",
                            not all(
                                torch.equal(after_junk[l][0], saved[l][0])
                                for l in range(LAYERS)
                            ),
                        )

                        pool.load_cpu_copy(saved, loc)
                        restored = pool.get_cpu_copy(loc)
                        checker.check(
                            "写回后再读回，与换出前逐元素相同",
                            all(
                                torch.equal(restored[l][0], saved[l][0])
                                for l in range(LAYERS)
                            ),
                        )
                    self._assert_checks(checker)
        finally:
            torch.npu.set_device(previous_device)


if __name__ == "__main__":
    unittest.main(verbosity=3)
