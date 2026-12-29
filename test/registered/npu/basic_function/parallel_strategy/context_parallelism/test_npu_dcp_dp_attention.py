import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=800, suite="extra-b-test-4-npu-a3")
register_npu_ci(est_time=800, suite="nightly-test-4-npu-a3", nightly=True)


class TestNPUDcpDpAttention(DcpGreyboxMixin, CustomTestCase):
    def test_dp_attention_toggle(self):
        self._run_script("dp_attention.py")


if __name__ == "__main__":
    unittest.main(verbosity=3)
