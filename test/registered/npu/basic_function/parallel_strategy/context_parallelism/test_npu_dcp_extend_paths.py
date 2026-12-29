import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-2-npu-a3")
register_npu_ci(est_time=600, suite="nightly-test-2-npu-a3", nightly=True)


class TestNPUDcpExtendPaths(DcpGreyboxMixin, CustomTestCase):
    def test_extend_query_and_gather_paths(self):
        self._run_script("extend_paths.py")


if __name__ == "__main__":
    unittest.main(verbosity=3)
