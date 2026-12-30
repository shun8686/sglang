"""Kimi-K3.1 索引分片。

Kimi-K3.1 开启 DCP 时，logprob 与 dcp=1 相差小于容差。
前置：小模型的架构是 KimiK31ForConditionalGeneration，配置里有 index_topk。
这两个条件成立时，模型代码才会打开索引分片。
"""

import unittest

from sglang.test.ascend.context_parallelism.model_config import check_k31_config
from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ascend.context_parallelism.server_runner import (
    Checker,
    Server,
    assert_dcp_active,
    compare_runs,
    generate,
    make_ids,
    require_tiny_model,
    server_args,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=600, suite="extra-b-test-2-npu-a3")

NAME = "dcp_kimi_k31"


class TestNPUDcpKimiK31(DcpGreyboxMixin, CustomTestCase):
    def test_kimi_k31_size1_vs_size2(self):
        cfg = self._load_config()
        model = self._require(
            require_tiny_model, cfg.get("tiny_k31_dir"), "tiny_k31_dir"
        )
        has_arch, has_index, archs = check_k31_config(model)
        if not (has_arch and has_index):
            self.skipTest(
                f"tiny_k31_dir 不是 Kimi-K3.1 结构（architectures={archs}，"
                f"index_topk={has_index}）；DCP 下不会打开索引分片"
            )
        tol = cfg.get("logprob_tol", 1e-3)
        rows = cfg.get("max_total_tokens", 4096)
        port = cfg.get("base_port", 31000)
        lengths = [5, 64, 500, 1000]
        prompts = [make_ids(n, 7000 + n) for n in lengths]
        server_a = Server(
            f"{NAME}-A",
            model,
            port,
            server_args(cfg, 2, 1, rows),
            cfg["cards"],
            cfg["work_dir"],
        )
        server_b = Server(
            f"{NAME}-B",
            model,
            port + 1,
            server_args(cfg, 2, 2, rows),
            cfg["cards"],
            cfg["work_dir"],
        )

        checker = Checker(NAME, cfg["work_dir"])
        checker.check(
            "小模型是 Kimi-K3.1 结构，索引分片的开关条件成立",
            True,
            f"architectures={archs}",
        )
        with server_a as server:
            runs_a = [generate(port, p) for p in prompts]
        with server_b as server:
            assert_dcp_active(checker, server, 2, rows)
            runs_b = [generate(port + 1, p) for p in prompts]

        max_diff, problems = compare_runs(runs_a, runs_b, tol)
        checker.check(
            f"dcp=1 对 dcp=2 的 logprob 差小于 {tol}",
            not problems,
            f"最大差 {max_diff:.3e}；{problems}",
        )
        self._assert_checks(checker)


if __name__ == "__main__":
    unittest.main(verbosity=3)
