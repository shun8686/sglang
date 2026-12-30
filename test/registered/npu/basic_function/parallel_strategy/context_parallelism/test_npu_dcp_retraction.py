"""DCP 下回收后重算。

小池、长输出、并发：请求被回收后重算，输出文本与单独发送时相同；
并且至少一个请求的 num_retractions 大于 0。
"""

import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ascend.context_parallelism.server_runner import (
    Checker,
    Server,
    assert_dcp_active,
    generate,
    make_ids,
    require_tiny_model,
    send_many,
    server_args,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-2-npu-a3")

NAME = "dcp_retraction"
WORKERS = 8
PROMPT_LEN = 256
NEW_TOKENS = 512


class TestNPUDcpRetraction(DcpGreyboxMixin, CustomTestCase):
    def test_retraction_recompute(self):
        cfg = self._load_config()
        model = self._require(
            require_tiny_model, cfg.get("tiny_glm_dir"), "tiny_glm_dir"
        )
        rows = cfg.get(
            "retraction_max_total_tokens",
            cfg.get("g10_max_total_tokens", 2048),
        )
        port = cfg.get("base_port", 31000)
        server = Server(
            NAME,
            model,
            port,
            server_args(cfg, 2, 2, rows),
            cfg["cards"],
            cfg["work_dir"],
            env={"SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "50"},
        )
        prompts = [make_ids(PROMPT_LEN, 10000 + i) for i in range(WORKERS)]

        checker = Checker(NAME, cfg["work_dir"])
        with server as s:
            assert_dcp_active(checker, s, 2, rows)
            concurrent = send_many(
                port, prompts, WORKERS, NEW_TOKENS, return_logprob=True
            )
            solo = [generate(port, p, NEW_TOKENS, return_logprob=True) for p in prompts]

        retracted = [r["meta"].get("num_retractions") for r in concurrent]
        checker.check(
            "至少一个请求被回收过（num_retractions 大于 0）",
            any(isinstance(n, int) and n > 0 for n in retracted),
            f"实际 {retracted}",
        )
        same = [a["text"] == b["text"] for a, b in zip(concurrent, solo)]
        checker.check(
            "并发时的输出文本与单独发送时相同",
            all(same),
            f"{sum(same)}/{len(same)} 条相同",
        )
        self._assert_checks(checker)


if __name__ == "__main__":
    unittest.main(verbosity=3)
