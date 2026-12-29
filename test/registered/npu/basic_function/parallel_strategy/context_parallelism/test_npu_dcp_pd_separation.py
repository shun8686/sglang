import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=900, suite="extra-b-test-4-npu-a3")
register_npu_ci(est_time=900, suite="nightly-test-4-npu-a3", nightly=True)


class TestNPUDcpPdSeparation(DcpGreyboxMixin, CustomTestCase):
    def test_pd_separation_router(self):
        self._run_script("pd_separation.py")


if __name__ == "__main__":
    unittest.main(verbosity=3)
