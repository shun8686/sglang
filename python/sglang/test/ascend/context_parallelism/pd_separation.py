"""预填充/解码分离 + decode 侧 DCP。

prefill 服务（tp=2）与 decode 服务（tp=2, dcp=2）分离，KV 经 Mooncake 传输引擎
从 prefill 节点传到 decode 节点；请求经 router 转发。判据：
  - decode 侧 DCP 激活（server_info.dcp_size == 2）；
  - 经 router 的两次相同请求输出文本一致（temp=0 确定性）；
  - 响应 meta 里包含 PD 分离相关信息（prefill/decode 均参与）。

前置：镜像带 sglang_router、mooncake_master 与 memfabric 库；本机起 mooncake
master 作为 PD KV 传输的元数据服务。
"""
import os
import signal
import subprocess
from pathlib import Path

from server_runner import (
    Checker, MooncakeMaster, PrerequisiteError, Server, assert_dcp_active,
    base_url, generate, http_get, make_ids, print_plan, require_tiny_model,
    run_main, server_args,
)

NAME = 'dcp_pd_separation'
PROMPT_LEN = 64
MOONCAKE_MASTER = '127.0.0.1:50051'
MOONCAKE_LIB = '/usr/local/python3.12.15/lib/python3.12/site-packages/mooncake'
MEMFABRIC_LIB = (
    '/usr/local/python3.12.15/lib/python3.12/site-packages/mooncake_transfer_engine_memfabric.libs'
)


def mooncake_env():
    return {
        'MOONCAKE_MASTER': MOONCAKE_MASTER,
        'MC_USE_TENT': '1',
        'MF_PROTOCOL': 'device_sdma',
        'MF_TRANSFER_TIMEOUT': '10000',
        'ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE': 'true',
        'LD_LIBRARY_PATH': MEMFABRIC_LIB + os.pathsep + MOONCAKE_LIB
                           + os.pathsep + os.environ.get('LD_LIBRARY_PATH', ''),
    }


class SglangRouter:
    """sglang_router 转发进程，退出时停掉整个进程组。"""

    def __init__(self, model, port, prefill_port, decode_port, log_dir):
        self.name = f'{NAME}-router'
        self.cards = ''
        self.env = {}
        self.model = model
        self.port = port
        self.log_path = Path(log_dir) / f'{NAME}-router.log'
        self.prefill_port = prefill_port
        self.decode_port = decode_port
        self.proc = None
        self.log_file = None

    def command(self):
        return [
            'sgl-router',
            '--model-id', self.model,
            '--worker-urls',
            f'http://127.0.0.1:{self.prefill_port}',
            f'http://127.0.0.1:{self.decode_port}',
            '--host', '127.0.0.1',
            '--port', str(self.port),
            '--no-tokenizer',
            '--request-timeout-secs', '1800',
            '--stale-request-timeout-secs', '1800',
            '--disable-circuit-breaker',
        ]

    def start(self):
        import time
        self.log_file = open(self.log_path, 'w', encoding='utf-8')
        self.proc = subprocess.Popen(
            self.command(), stdout=self.log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f'router 启动失败（退出码 {self.proc.returncode}），见 {self.log_path}'
                )
            try:
                from server_runner import http_ok
                if http_ok(base_url(self.port) + '/readiness'):
                    return self
            except Exception:
                pass
            time.sleep(2)
        self.stop()
        raise RuntimeError(f'router 在 120 秒内没有就绪，见 {self.log_path}')

    def stop(self):
        try:
            if self.proc is not None and self.proc.poll() is None:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=30)
        except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
            pass
        finally:
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()


def run(cfg, args, rest):
    model = require_tiny_model(cfg.get('tiny_kimi_dir'), 'tiny_kimi_dir')
    rows = cfg.get(
        'pd_separation_max_total_tokens',
        cfg.get('g6_max_total_tokens', cfg.get('max_total_tokens', 1024)),
    )
    base = cfg.get('base_port', 31000)
    prefill_port, decode_port, router_port = base, base + 1, base + 2
    cards = [x.strip() for x in str(cfg.get('cards', '')).split(',') if x.strip()]
    cards_4 = [x.strip() for x in str(cfg.get('cards_4', '')).split(',') if x.strip()]
    if len(cards) < 2 or len(cards_4) < 4:
        raise PrerequisiteError('该用例需要至少 4 张卡（cards_4 配置 4 张）')
    prefill_cards = ','.join(cards_4[:2])
    decode_cards = ','.join(cards_4[2:])

    prefill_args = [
        '--disaggregation-mode', 'prefill',
        '--disaggregation-transfer-backend', 'mooncake',
    ]
    decode_args = [
        '--disaggregation-mode', 'decode',
        '--disaggregation-transfer-backend', 'mooncake',
    ]
    prefill = Server(
        f'{NAME}-prefill', model, prefill_port,
        server_args(cfg, 2, 1, rows, prefill_args),
        prefill_cards, cfg['work_dir'], env=mooncake_env(),
    )
    decode = Server(
        f'{NAME}-decode', model, decode_port,
        server_args(cfg, 2, 2, rows, decode_args),
        decode_cards, cfg['work_dir'], env=mooncake_env(),
    )
    router = SglangRouter(model, router_port, prefill_port, decode_port, cfg['work_dir'])
    master = MooncakeMaster(MOONCAKE_MASTER, cfg['work_dir'])
    prompts = [make_ids(PROMPT_LEN, 9700 + i) for i in range(4)]

    if args.plan:
        print_plan(
            NAME, [prefill, decode, router],
            f'先起 mooncake master（{MOONCAKE_MASTER}）；prefill(tp2, 卡{prefill_cards})'
            f'与 decode(tp2/dcp2, 卡{decode_cards}) 分离，router 转发端口 {router_port}。'
            f'经 router 发 {len(prompts)} 个请求两次，比较输出一致性；'
            f'并校验 decode 侧 dcp_size=2。',
        )
        return

    checker = Checker(NAME, cfg['work_dir'])
    master.start()
    try:
        with prefill:
            with decode as s:
                assert_dcp_active(checker, s, 2, rows)
                prefill_info = http_get(base_url(prefill_port) + '/server_info')
                decode_info = http_get(base_url(decode_port) + '/server_info')
                with router:
                    runs_a = [generate(router_port, p) for p in prompts]
                    runs_b = [generate(router_port, p) for p in prompts]
    finally:
        master.stop()

    checker.check(
        'prefill/decode 两侧 server_info 角色正确',
        prefill_info.get('disaggregation_mode') == 'prefill'
        and decode_info.get('disaggregation_mode') == 'decode',
        f"prefill={prefill_info.get('disaggregation_mode')} "
        f"decode={decode_info.get('disaggregation_mode')}",
    )
    same = [a['text'] == b['text'] for a, b in zip(runs_a, runs_b)]
    checker.check(
        '经 router 的两次请求输出文本一致（temp=0 确定性）',
        all(same),
        f'{sum(same)}/{len(same)} 条相同',
    )
    # PD 链路真实走过 prefill：prefill 日志里应能看到每条请求的预填充批处理。
    handled = prefill.read_log().count(f'#new-token: {PROMPT_LEN},')
    checker.check(
        'prefill 实际处理了全部请求的预填充',
        handled >= len(prompts) * 2,
        f'Prefill batch 中 #new-token={PROMPT_LEN} 出现 {handled} 次，期望至少 {len(prompts) * 2}',
    )
    checker.finish()


run_main(NAME, run)
