"""预填充/解码分离 + decode 侧 DCP。

prefill 服务（tp=2）与 decode 服务（tp=2, dcp=2）分离，KV 经 Mooncake 传输引擎
从 prefill 节点传到 decode 节点；请求经 router 转发。判据：
  - decode 侧 DCP 激活（server_info.dcp_size == 2）；
  - 经 router 的两次相同请求输出文本一致（temp=0 确定性）；
  - prefill 实际处理了全部请求的预填充。

前置：镜像带 sglang_router、mooncake_master 与 memfabric 库；本机起 mooncake
master 作为 PD KV 传输的元数据服务。
"""

import unittest

from sglang.test.ascend.context_parallelism.runner import DcpGreyboxMixin
from sglang.test.ascend.context_parallelism.server_runner import (
    MOONCAKE_MASTER,
    Checker,
    MooncakeMaster,
    Server,
    SglangRouter,
    assert_dcp_active,
    generate,
    http_get,
    make_ids,
    mooncake_env,
    require_tiny_model,
    server_args,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=900, suite="nightly-test-4-npu-a3", nightly=True)

NAME = "dcp_pd_separation"
PROMPT_LEN = 64


class TestNPUDcpPdSeparation(DcpGreyboxMixin, CustomTestCase):
    def test_pd_separation_router(self):
        cfg = self._load_config()
        model = self._require(
            require_tiny_model, cfg.get("tiny_kimi_dir"), "tiny_kimi_dir"
        )
        rows = cfg.get(
            "pd_separation_max_total_tokens",
            cfg.get("g6_max_total_tokens", cfg.get("max_total_tokens", 1024)),
        )
        base = cfg.get("base_port", 31000)
        prefill_port, decode_port, router_port = base, base + 1, base + 2
        cards = [x.strip() for x in str(cfg.get("cards", "")).split(",") if x.strip()]
        cards_4 = [
            x.strip() for x in str(cfg.get("cards_4", "")).split(",") if x.strip()
        ]
        if len(cards) < 2 or len(cards_4) < 4:
            self.skipTest("该用例需要至少 4 张卡（cards_4 配置 4 张）")
        prefill_cards = ",".join(cards_4[:2])
        decode_cards = ",".join(cards_4[2:])

        prefill_args = [
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-transfer-backend",
            "mooncake",
        ]
        decode_args = [
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "mooncake",
        ]
        prefill = Server(
            f"{NAME}-prefill",
            model,
            prefill_port,
            server_args(cfg, 2, 1, rows, prefill_args),
            prefill_cards,
            cfg["work_dir"],
            env=mooncake_env(),
        )
        decode = Server(
            f"{NAME}-decode",
            model,
            decode_port,
            server_args(cfg, 2, 2, rows, decode_args),
            decode_cards,
            cfg["work_dir"],
            env=mooncake_env(),
        )
        router = SglangRouter(
            f"{NAME}-router",
            model,
            router_port,
            prefill_port,
            decode_port,
            cfg["work_dir"],
        )
        master = MooncakeMaster(MOONCAKE_MASTER, cfg["work_dir"])
        prompts = [make_ids(PROMPT_LEN, 9700 + i) for i in range(4)]

        checker = Checker(NAME, cfg["work_dir"])
        self._require(master.start)
        try:
            with prefill:
                with decode as s:
                    assert_dcp_active(checker, s, 2, rows)
                    prefill_info = http_get(base_url(prefill_port) + "/server_info")
                    decode_info = http_get(base_url(decode_port) + "/server_info")
                    with router:
                        runs_a = [generate(router_port, p) for p in prompts]
                        runs_b = [generate(router_port, p) for p in prompts]
        finally:
            master.stop()

        checker.check(
            "prefill/decode 两侧 server_info 角色正确",
            prefill_info.get("disaggregation_mode") == "prefill"
            and decode_info.get("disaggregation_mode") == "decode",
            f"prefill={prefill_info.get('disaggregation_mode')} "
            f"decode={decode_info.get('disaggregation_mode')}",
        )
        same = [a["text"] == b["text"] for a, b in zip(runs_a, runs_b)]
        checker.check(
            "经 router 的两次请求输出文本一致（temp=0 确定性）",
            all(same),
            f"{sum(same)}/{len(same)} 条相同",
        )
        handled = prefill.read_log().count(f"#new-token: {PROMPT_LEN},")
        checker.check(
            "prefill 实际处理了全部请求的预填充",
            handled >= len(prompts) * 2,
            f"Prefill batch 中 #new-token={PROMPT_LEN} 出现 {handled} 次，"
            f"期望至少 {len(prompts) * 2}",
        )
        self._assert_checks(checker)


if __name__ == "__main__":
    unittest.main(verbosity=3)
