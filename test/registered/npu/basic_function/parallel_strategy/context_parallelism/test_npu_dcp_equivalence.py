"""DCP 大小 1 与 2 的结果等价。

dcp=c 与 dcp=1 的逐 token logprob 最大差小于容差；图重放与逐算子执行一致；Q 复制开关一致。
跑两个模型结构：dense MLA（Kimi-K3 结构）和 DSA（GLM-5.3 结构）。
"""

import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ascend.context_parallelism.server_runner import (
    Checker,
    Server,
    assert_dcp_active,
    boundary_lengths,
    compare_runs,
    generate,
    make_ids,
    require_tiny_model,
    server_args,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1200, suite="extra-b-test-2-npu-a3")

NAME = "dcp_equivalence"
VARIANTS = {
    "A": {"dcp": 1, "extra": []},
    "B": {"dcp": 2, "extra": []},
    "C": {"dcp": 2, "extra": ["--disable-decode-cuda-graph"]},
    "D": {"dcp": 2, "extra": ["--no-dcp-replicate-q-proj"]},
}
PAIRS = (("A", "B"), ("A", "C"), ("B", "D"))


class TestNPUDcpEquivalence(DcpGreyboxMixin, CustomTestCase):
    def test_dcp_size1_vs_size2_equivalence(self):
        cfg = self._load_config()
        tol = cfg.get("logprob_tol", 1e-3)
        rows = cfg.get("max_total_tokens", 4096)
        port = cfg.get("base_port", 31000)
        selected = cfg.get("dcp_models", cfg.get("g1_models"))
        candidates = [
            (
                "dense_mla",
                self._require(
                    require_tiny_model, cfg.get("tiny_kimi_dir"), "tiny_kimi_dir"
                ),
            ),
            (
                "dsa",
                self._require(
                    require_tiny_model, cfg.get("tiny_glm_dir"), "tiny_glm_dir"
                ),
            ),
        ]
        models = (
            candidates if not selected else [m for m in candidates if m[0] in selected]
        )
        if not models:
            self.skipTest(f"dcp_models={selected} 没有匹配的模型")
        lengths = boundary_lengths()
        prompts = [make_ids(n, 1000 + n) for n in lengths]

        def make(model_name, model_dir, variant):
            spec = VARIANTS[variant]
            return Server(
                f"{NAME}-{model_name}-{variant}",
                model_dir,
                port,
                server_args(cfg, 2, spec["dcp"], rows, spec["extra"]),
                cfg["cards"],
                cfg["work_dir"],
            )

        checker = Checker(NAME, cfg["work_dir"])
        for model_name, model_dir in models:
            runs = {}
            for variant in VARIANTS:
                with make(model_name, model_dir, variant) as server:
                    if VARIANTS[variant]["dcp"] > 1:
                        assert_dcp_active(
                            checker, server, VARIANTS[variant]["dcp"], rows
                        )
                    runs[variant] = [generate(port, p) for p in prompts]
            for left, right in PAIRS:
                max_diff, problems = compare_runs(runs[left], runs[right], tol)
                checker.check(
                    f"{model_name}: {left} 对 {right} 的 logprob 差小于 {tol}",
                    not problems,
                    f"最大差 {max_diff:.3e}；{problems}",
                )
        self._assert_checks(checker)


if __name__ == "__main__":
    unittest.main(verbosity=3)
