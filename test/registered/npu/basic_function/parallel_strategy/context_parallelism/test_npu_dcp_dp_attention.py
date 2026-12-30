"""DCP 与注意力数据并行开关对比。

DCP 与 DP attention 同开、并发大于 1 时，logprob 与关闭 DP attention 时相差小于容差。
需要 4 张卡。
"""

import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ascend.context_parallelism.server_runner import (
    Checker,
    Server,
    assert_dcp_active,
    base_url,
    compare_runs,
    http_get,
    make_ids,
    require_tiny_model,
    send_many,
    server_args,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=800, suite="nightly-test-4-npu-a3", nightly=True)

NAME = "dcp_dp_attention"
WORKERS = 8


class TestNPUDcpDpAttention(DcpGreyboxMixin, CustomTestCase):
    def test_dp_attention_toggle(self):
        cfg = self._load_config()
        cards = cfg.get("cards_4")
        if not cards:
            self.skipTest("配置缺少 cards_4；该用例需要 4 张卡")
        model = self._require(
            require_tiny_model, cfg.get("tiny_glm_dir"), "tiny_glm_dir"
        )
        tol = cfg.get("logprob_tol", 1e-3)
        rows = cfg.get("max_total_tokens", 4096)
        port = cfg.get("base_port", 31000)
        lengths = [5, 64, 500, 1000, 5, 64, 500, 1000]
        prompts = [make_ids(n, 3000 + n) for n in lengths]
        server_x = Server(
            f"{NAME}-X",
            model,
            port,
            server_args(cfg, 4, 2, rows, ["--attn-dp-size", 2]),
            cards,
            cfg["work_dir"],
        )
        server_y = Server(
            f"{NAME}-Y",
            model,
            port + 1,
            server_args(cfg, 4, 2, rows),
            cards,
            cfg["work_dir"],
        )

        checker = Checker(NAME, cfg["work_dir"])
        with server_x as server:
            assert_dcp_active(checker, server, 2, rows)
            info = http_get(base_url(port) + "/server_info")
            checker.check(
                "X 的 attn_dp_size 等于 2",
                info.get("attn_dp_size") == 2,
                f"实际 {info.get('attn_dp_size')}",
            )
            runs_x = send_many(port, prompts, WORKERS)
        with server_y as server:
            assert_dcp_active(checker, server, 2, rows)
            runs_y = send_many(port + 1, prompts, WORKERS)

        max_diff, problems = compare_runs(runs_x, runs_y, tol)
        checker.check(
            f"开/关 DP attention 的 logprob 差小于 {tol}",
            not problems,
            f"最大差 {max_diff:.3e}；{problems}",
        )
        self._assert_checks(checker)


if __name__ == "__main__":
    unittest.main(verbosity=3)
