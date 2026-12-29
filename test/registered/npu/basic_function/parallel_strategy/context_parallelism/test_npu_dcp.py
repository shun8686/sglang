import random
import unittest
from urllib.parse import urlparse

import requests

from sglang.test.ascend.test_ascend_utils import DEEPSEEK_CODER_V2_LITE_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=600, suite="extra-b-test-4-npu-a3")
register_npu_ci(est_time=600, suite="nightly-test-4-npu-a3", nightly=True)

# 64-token pages become 256-token logical pages under --dcp-size 4.
INPUT_LENGTHS = (1, 63, 64, 65, 255, 256, 257, 511, 512, 513)
LOGPROB_TOLERANCE = 1e-3
MAX_NEW_TOKENS = 8


class TestNPUDcpSize4MatchesDcpSize1(CustomTestCase):
    """Verify that --dcp-size 4 preserves decode results across page boundaries.

    The four ranks share the same model and page size. The baseline runs with
    the same tensor-parallel layout and --dcp-size 1, so a mismatch isolates
    DCP sharding, gather/LSE merge, and rank-local page addressing from
    unrelated topology or quantization differences.
    """

    @classmethod
    def setUpClass(cls):
        cls.model = DEEPSEEK_CODER_V2_LITE_WEIGHTS_PATH

    @staticmethod
    def _base_url(offset=0):
        parsed = urlparse(DEFAULT_URL_FOR_TEST)
        return f"{parsed.scheme}://{parsed.hostname}:{parsed.port + offset}"

    @classmethod
    def _launch(cls, base_url, dcp_size):
        return popen_launch_server(
            cls.model,
            base_url,
            timeout=3 * DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--attention-backend",
                "ascend",
                "--tp-size",
                "4",
                "--dcp-size",
                str(dcp_size),
                "--page-size",
                "64",
                "--max-total-tokens",
                "4096",
                "--mem-fraction-static",
                "0.6",
                "--disable-radix-cache",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
            ],
        )

    @staticmethod
    def _shutdown(process):
        if process is not None:
            terminate_and_kill_process_tree(process)

    @staticmethod
    def _make_prompts():
        rng = random.Random(20261229)
        return {
            length: [rng.randrange(1000, 30000) for _ in range(length)]
            for length in INPUT_LENGTHS
        }

    @staticmethod
    def _generate(base_url, input_ids):
        response = requests.post(
            base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "ignore_eos": True,
                },
                "return_logprob": True,
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        meta = data["meta_info"]
        logprobs = [
            float(item[0]) if isinstance(item, (list, tuple)) else float(item)
            for item in (meta.get("output_token_logprobs") or [])
        ]
        return data.get("text", ""), logprobs

    def test_dcp_size4_matches_dcp_size1(self):
        prompts = self._make_prompts()
        baseline_url = self._base_url(offset=1)
        dcp4_url = self._base_url()
        baseline = None
        dcp4 = None
        try:
            baseline = self._launch(baseline_url, dcp_size=1)
            baseline_info = requests.get(
                baseline_url + "/server_info", timeout=60
            ).json()
            self.assertEqual(baseline_info.get("dcp_size"), 1)
            baseline_outputs = {
                length: self._generate(baseline_url, prompt)
                for length, prompt in prompts.items()
            }

            self._shutdown(baseline)
            baseline = None

            dcp4 = self._launch(dcp4_url, dcp_size=4)
            dcp4_info = requests.get(dcp4_url + "/server_info", timeout=60).json()
            self.assertEqual(dcp4_info.get("dcp_size"), 4)
            self.assertGreater(dcp4_info.get("max_total_num_tokens", 0), 0)
            dcp4_outputs = {
                length: self._generate(dcp4_url, prompt)
                for length, prompt in prompts.items()
            }

            for length in INPUT_LENGTHS:
                baseline_text, baseline_logprobs = baseline_outputs[length]
                dcp4_text, dcp4_logprobs = dcp4_outputs[length]
                with self.subTest(input_len=length):
                    self.assertEqual(dcp4_text, baseline_text)
                    self.assertEqual(len(dcp4_logprobs), len(baseline_logprobs))
                    self.assertGreater(len(dcp4_logprobs), 0)
                    for baseline_lp, dcp4_lp in zip(
                        baseline_logprobs, dcp4_logprobs
                    ):
                        self.assertAlmostEqual(
                            dcp4_lp,
                            baseline_lp,
                            delta=LOGPROB_TOLERANCE,
                        )
        finally:
            self._shutdown(dcp4)
            self._shutdown(baseline)


if __name__ == "__main__":
    unittest.main(verbosity=3)
