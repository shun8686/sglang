import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-2-npu-a3")
register_npu_ci(est_time=600, suite="nightly-test-2-npu-a3", nightly=True)


class TestNPUDcpKimiK31(DcpGreyboxMixin, CustomTestCase):
    def test_kimi_k31_size1_vs_size2(self):
        self._run_script("kimi_k31.py")


if __name__ == "__main__":
    unittest.main(verbosity=3)
