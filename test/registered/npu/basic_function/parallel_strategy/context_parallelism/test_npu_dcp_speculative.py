"""DCP 下投机解码开/关。

DCP 与投机解码同开时，输出与关闭投机解码时一致；至少一个请求的 spec_accept_length 大于 1。
前置：一个小模型加草稿（NEXTN 头或独立草稿模型），参数写在配置的 spec_args 里。
"""

import unittest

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

register_npu_ci(est_time=600, suite="nightly-test-2-npu-a3", nightly=True)

NAME = "dcp_speculative"


class TestNPUDcpSpeculative(DcpGreyboxMixin, CustomTestCase):
    def test_speculative_decoding_toggle(self):
        cfg = self._load_config()
        spec_args = cfg.get("spec_args")
        if not spec_args:
            self.skipTest("配置缺少 spec_args；投机解码需要一个带草稿的小模型")
        model = self._require(
            require_tiny_model, cfg.get("tiny_glm_dir"), "tiny_glm_dir"
        )
        tol = cfg.get("logprob_tol", 1e-3)
        rows = cfg.get("max_total_tokens", 4096)
        port = cfg.get("base_port", 31000)
        lengths = [5, 64, 500, 1000]
        prompts = [make_ids(n, 2000 + n) for n in lengths]
        server_x = Server(
            f"{NAME}-X",
            model,
            port,
            server_args(cfg, 2, 2, rows, spec_args),
            cfg["cards"],
            cfg["work_dir"],
        )
        server_y = Server(
            f"{NAME}-Y",
            model,
            port + 1,
            server_args(cfg, 2, 2, rows),
            cfg["cards"],
            cfg["work_dir"],
        )

        checker = Checker(NAME, cfg["work_dir"])
        with server_x as server:
            assert_dcp_active(checker, server, 2, rows)
            runs_x = [generate(port, p) for p in prompts]
        with server_y as server:
            assert_dcp_active(checker, server, 2, rows)
            runs_y = [generate(port + 1, p) for p in prompts]

        max_diff, problems = compare_runs(runs_x, runs_y, tol)
        checker.check(
            f"开/关投机解码的 logprob 差小于 {tol}",
            not problems,
            f"最大差 {max_diff:.3e}；{problems}",
        )
        accepts = [r["meta"].get("spec_accept_length") for r in runs_x]
        checker.check(
            "至少一个请求的 spec_accept_length 大于 1",
            any(isinstance(a, (int, float)) and a > 1 for a in accepts),
            f"实际 {accepts}",
        )
        self._assert_checks(checker)


if __name__ == "__main__":
    unittest.main(verbosity=3)
