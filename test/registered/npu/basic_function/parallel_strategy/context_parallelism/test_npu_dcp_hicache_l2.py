import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-2-npu-a3")
register_npu_ci(est_time=60, suite="nightly-test-2-npu-a3", nightly=True)


class TestNPUDcpHiCacheL2(DcpGreyboxMixin, CustomTestCase):
    def test_hicache_l2_roundtrip(self):
        cfg = self._load_config()
        cards = [c.strip() for c in str(cfg.get("cards", "")).split(",") if c.strip()]
        if len(cards) < 2:
            self.skipTest("DCP greybox HiCache L2 needs two NPU cards")
        for rank, card in enumerate(cards[:2]):
            self._run_script(
                "hicache_l2.py",
                "--dcp-rank",
                str(rank),
                "--card",
                card,
            )


if __name__ == "__main__":
    unittest.main(verbosity=3)
