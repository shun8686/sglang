import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="nightly-test-2-npu-a3", nightly=True)


class TestNPUDcpKvCpuCopy(DcpGreyboxMixin, CustomTestCase):
    def test_kv_cpu_copy_roundtrip(self):
        cfg = self._load_config()
        cards = [c.strip() for c in str(cfg.get("cards", "")).split(",") if c.strip()]
        if len(cards) < 2:
            self.skipTest("DCP KV CPU copy roundtrip needs two NPU cards")
        for rank, card in enumerate(cards[:2]):
            self._run_script(
                "kv_cpu_copy.py",
                "--dcp-rank",
                str(rank),
                "--card",
                card,
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)
