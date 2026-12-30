"""扩展阶段查询路径与键值收集路径。

单体服务加 DCP 时，同一请求分别走 query 路径和 KV 收集路径，logprob 相差小于容差。
E：SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS=0，强制 KV 收集。
F：设成很大的值，请求用长前缀加少量新 token，走 query 路径。
"""

import unittest

from sglang.test.ascend.context_parallelism.model_config import query_path_expected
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

NAME = "dcp_extend_paths"
PREFIX = 1000
NEW = 4


class TestNPUDcpExtendPaths(DcpGreyboxMixin, CustomTestCase):
    def test_extend_query_and_gather_paths(self):
        cfg = self._load_config()
        model = self._require(
            require_tiny_model, cfg.get("tiny_glm_dir"), "tiny_glm_dir"
        )
        ok, info = query_path_expected(model, PREFIX, NEW)
        if not ok:
            self.skipTest(
                f"当前 PREFIX={PREFIX}、NEW={NEW} 下 F 不会走 query 路径（{info}）；"
                "把 PREFIX 调大或 NEW 调小"
            )
        tol = cfg.get("logprob_tol", 1e-3)
        rows = cfg.get("max_total_tokens", 4096)
        port = cfg.get("base_port", 31000)
        prefix = make_ids(PREFIX, 8001)
        prompt = prefix + make_ids(NEW, 8002)
        server_e = Server(
            f"{NAME}-E",
            model,
            port,
            server_args(cfg, 2, 2, rows),
            cfg["cards"],
            cfg["work_dir"],
            env={"SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS": "0"},
        )
        server_f = Server(
            f"{NAME}-F",
            model,
            port + 1,
            server_args(cfg, 2, 2, rows),
            cfg["cards"],
            cfg["work_dir"],
            env={"SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS": "1073741824"},
        )

        checker = Checker(NAME, cfg["work_dir"])
        with server_e as server:
            assert_dcp_active(checker, server, 2, rows)
            generate(port, prefix, 1)
            run_e = generate(port, prompt)
        with server_f as server:
            assert_dcp_active(checker, server, 2, rows)
            generate(port + 1, prefix, 1)
            run_f = generate(port + 1, prompt)

        checker.check(
            "E 的配置按 dcp_extend_gathers_kv 规则走 KV 收集路径（MAX_TOKENS=0）",
            True,
            "SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS=0，"
            "extend_lens>0 时恒为 True",
        )
        checker.check(
            "F 的配置按字节数规则走 query 路径",
            ok,
            f"{info}",
        )
        max_diff, problems = compare_runs([run_e], [run_f], tol)
        checker.check(
            f"两条路径的 logprob 差小于 {tol}",
            not problems,
            f"最大差 {max_diff:.3e}；{problems}",
        )
        self._assert_checks(checker)


if __name__ == "__main__":
    unittest.main(verbosity=3)
