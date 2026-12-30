"""DCP 灰盒用例的公共部分：配置、起服务、发请求、比较、结果。

只用标准库。导入时不依赖 sglang、torch、requests。
"""
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LAUNCHER = 'sglang.launch_server'
# Extra environment applied to every launched server, from config["server_env"].
# Used on NPU to enable the FIA MLA decode operator (ASCEND_USE_FIA=1), which the
# MLA DCP decode path requires for the softmax LSE.
SERVER_ENV = {}


class PrerequisiteError(Exception):
    """环境不满足，用例应跳过而不是失败。"""


def load_config(path):
    with open(path, encoding='utf-8') as f:
        cfg = json.load(f)
    for key in ('cards', 'work_dir'):
        if not cfg.get(key):
            raise PrerequisiteError(f'配置缺少必填项: {key}')
    global LAUNCHER
    LAUNCHER = cfg.get('launcher_module', 'sglang.launch_server')
    global SERVER_ENV
    SERVER_ENV = dict(cfg.get('server_env', {}))
    return cfg


def require_tiny_model(path, name):
    if not path:
        raise PrerequisiteError(f'配置缺少 {name}')
    p = Path(path)
    if not (p / 'config.json').exists():
        raise PrerequisiteError(f'{name} 不是模型目录（没有 config.json）: {path}')
    weights = list(p.glob('*.safetensors')) + list(p.glob('*.bin')) + list(p.glob('*.pt'))
    if not weights:
        raise PrerequisiteError(
            f'{name} 里没有权重文件: {path}。先用 tiny_model.py 生成。'
            '不能用 --load-format dummy：dummy 权重的取值依赖参数形状，'
            'DCP 改变每张卡持有的头数，两种配置的权重不同，输出不可比。'
        )
    return str(p)


def visible_device_index(card):
    """Map a configured card ID to the index visible in this process."""
    visible = os.environ.get('ASCEND_RT_VISIBLE_DEVICES')
    if visible:
        devices = [d.strip() for d in visible.split(',') if d.strip()]
        if str(card) in devices:
            return devices.index(str(card))
    return int(card)


def base_url(port):
    return f'http://127.0.0.1:{port}'


def http_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def http_ok(url, timeout=5):
    """只看状态码。/health 返回 200 且 body 为空，不能按 JSON 解析。"""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status == 200


def http_post(url, payload, timeout=1800):
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def check_port_free(port, name):
    """端口上有东西在监听就报错。共用机器上可能有残留服务，不能顶替它。"""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(2)
        if probe.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'{name}: 端口 {port} 已有服务在监听。先确认是什么，再继续。')


class Server:
    """一个 sglang 服务进程。用法：with Server(...) as s: ...；退出时停掉整个进程组。"""

    def __init__(self, name, model_path, port, args, cards, log_dir, env=None, timeout=1800):
        self.name = name
        self.model_path = model_path
        self.port = port
        self.args = [str(a) for a in args]
        self.cards = cards
        self.env = dict(env or {})
        self.timeout = timeout
        self.log_path = Path(log_dir) / f'{self.name}.log'
        self.proc = None
        self.log_file = None

    def command(self):
        return [
            sys.executable, '-m', LAUNCHER,
            '--model-path', self.model_path,
            '--host', '127.0.0.1', '--port', str(self.port),
            '--device', 'npu',
        ] + self.args

    def start(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        check_port_free(self.port, self.name)
        env = os.environ.copy()
        env['ASCEND_RT_VISIBLE_DEVICES'] = str(self.cards)
        env.update(self.env)
        env.update(SERVER_ENV)
        if LAUNCHER != 'sglang.launch_server':
            here = str(Path(__file__).resolve().parent)
            env['PYTHONPATH'] = here + os.pathsep + env.get('PYTHONPATH', '')
        self.log_file = open(self.log_path, 'w', encoding='utf-8')
        self.proc = subprocess.Popen(
            self.command(), stdout=self.log_file, stderr=subprocess.STDOUT,
            env=env, start_new_session=True,
        )
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f'{self.name} 启动失败（退出码 {self.proc.returncode}），见 {self.log_path}'
                )
            try:
                if http_ok(base_url(self.port) + '/health') and self.proc.poll() is None:
                    return self
            except Exception:
                pass
            time.sleep(5)
        self.stop()
        raise RuntimeError(f'{self.name} 在 {self.timeout} 秒内没有就绪，见 {self.log_path}')

    def stop(self):
        try:
            if self.proc is not None and self.proc.poll() is None:
                steps = [(signal.SIGTERM, 180)]
                if hasattr(signal, 'SIGKILL'):
                    steps.append((signal.SIGKILL, 60))
                for sig, wait in steps:
                    try:
                        if hasattr(os, 'killpg'):
                            os.killpg(os.getpgid(self.proc.pid), sig)
                        else:
                            self.proc.send_signal(sig)
                    except (ProcessLookupError, PermissionError, OSError):
                        break
                    try:
                        self.proc.wait(timeout=wait)
                        break
                    except subprocess.TimeoutExpired:
                        continue
        finally:
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.stop()

    def read_log(self):
        return self.log_path.read_text(encoding='utf-8', errors='replace')


def server_args(cfg, tp, dcp, rows=None, extra=None):
    rows = rows if rows is not None else cfg.get('max_total_tokens', 4096)
    args = [
        '--tp-size', tp,
        '--dcp-size', dcp,
        '--page-size', cfg.get('page_size', 1),
        '--max-total-tokens', rows,
        '--mem-fraction-static', cfg.get('mem_fraction_static', 0.2),
        '--cuda-graph-max-bs-decode', cfg.get('cuda_graph_max_bs', 8),
        '--trust-remote-code',
    ]
    if cfg.get('disable_multimodal', True):
        args.append('--disable-multimodal')
    args += list(cfg.get('extra_common_args', []))
    return args + list(extra or [])


def generate(port, input_ids, max_new_tokens=16, extra=None, return_logprob=True):
    payload = {
        'input_ids': [int(x) for x in input_ids],
        'sampling_params': {
            'temperature': 0.0,
            'max_new_tokens': max_new_tokens,
            'ignore_eos': True,
        },
        'return_logprob': return_logprob,
    }
    if extra:
        payload.update(extra)
    resp = http_post(base_url(port) + '/generate', payload)
    meta = resp.get('meta_info', {})
    logprobs = []
    for item in meta.get('output_token_logprobs') or []:
        logprobs.append(float(item[0]) if isinstance(item, (list, tuple)) else float(item))
    return {'text': resp.get('text', ''), 'logprobs': logprobs, 'meta': meta}


def send_many(port, prompts, workers, max_new_tokens=16, return_logprob=True):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(
            lambda p: generate(port, p, max_new_tokens, return_logprob=return_logprob),
            prompts,
        ))


def make_ids(length, seed):
    rng = random.Random(seed)
    return [rng.randrange(1000, 30000) for _ in range(length)]


def boundary_lengths():
    return [1, 2, 3, 4, 5, 7, 8, 9, 63, 64, 65, 127, 128, 129, 500, 1000]


def compare_runs(runs_a, runs_b, tol):
    if len(runs_a) != len(runs_b):
        return float('inf'), [f'请求数不同: {len(runs_a)} 对 {len(runs_b)}']
    problems = []
    max_diff = 0.0
    for i, (a, b) in enumerate(zip(runs_a, runs_b)):
        if a['text'] != b['text']:
            problems.append(f'第 {i} 条文本不同')
        if len(a['logprobs']) != len(b['logprobs']):
            problems.append(
                f'第 {i} 条输出长度不同: {len(a["logprobs"])} 对 {len(b["logprobs"])}'
            )
            continue
        diff = max((abs(x - y) for x, y in zip(a['logprobs'], b['logprobs'])), default=0.0)
        max_diff = max(max_diff, diff)
        if diff > tol:
            problems.append(f'第 {i} 条 logprob 最大差 {diff:.3e} 超过容差 {tol}')
    return max_diff, problems


def assert_dcp_active(checker, server, dcp_size, rows_per_rank):
    log = server.read_log()
    checker.check(
        f'{server.name}: 启动日志有 DCP enabled',
        'DCP enabled, dcp_size=' in log,
    )
    info = http_get(base_url(server.port) + '/server_info')
    checker.check(
        f'{server.name}: server_info 的 dcp_size 等于 {dcp_size}',
        info.get('dcp_size') == dcp_size,
        f'实际 {info.get("dcp_size")}',
    )
    checker.check(
        f'{server.name}: dcp_comm_backend 是 a2a 或 ag_rs',
        info.get('dcp_comm_backend') in ('a2a', 'ag_rs'),
        f'实际 {info.get("dcp_comm_backend")}',
    )
    checker.check(
        f'{server.name}: max_total_num_tokens 等于每卡行数 × c',
        info.get('max_total_num_tokens') == rows_per_rank * dcp_size,
        f'实际 {info.get("max_total_num_tokens")}，期望 {rows_per_rank * dcp_size}',
    )


class Checker:
    def __init__(self, name, work_dir):
        self.name = name
        self.work_dir = Path(work_dir)
        self.items = []

    def check(self, label, ok, detail=''):
        self.items.append({'label': label, 'ok': bool(ok), 'detail': detail})
        print(f'  [{"PASS" if ok else "FAIL"}] {label} {detail}')

    def finish(self):
        ok = all(item['ok'] for item in self.items)
        out = self.work_dir / 'results'
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f'{self.name}.json', 'w', encoding='utf-8') as f:
            json.dump(
                {'name': self.name, 'status': 'PASS' if ok else 'FAIL', 'items': self.items},
                f, ensure_ascii=False, indent=2,
            )
        print(f'RESULT {self.name} {"PASS" if ok else "FAIL"}')
        return self


class MooncakeMaster:
    """本机 mooncake master 进程（L3 存储 / PD 传输的元数据服务）。

    用 ``mooncake_master --rpc_address=<ip> --rpc_port=<port>`` 启动，退出时停掉整个进程组。
    """

    def __init__(self, host_port, log_dir):
        self.addr = host_port
        self.host, self.port = host_port.split(':')
        self.log_path = Path(log_dir) / 'mooncake_master.log'
        self.proc = None
        self.log_file = None

    def start(self):
        import time
        self.log_file = open(self.log_path, 'w', encoding='utf-8')
        command = [
            'mooncake_master',
            f'--rpc_address={self.host}',
            f'--rpc_port={self.port}',
            '--metrics_host=127.0.0.1',
            f'--metrics_port={int(self.port) + 5000}',
            '--eviction_high_watermark_ratio=0.95',
        ]
        self.proc = subprocess.Popen(
            command,
            stdout=self.log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        time.sleep(3)
        if self.proc.poll() is not None:
            raise PrerequisiteError(
                f'mooncake master 启动失败（退出码 {self.proc.returncode}），见 {self.log_path}'
            )
        return self

    def stop(self):
        try:
            if self.proc is not None and self.proc.poll() is None:
                if hasattr(os, 'killpg'):
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                else:
                    self.proc.terminate()
                self.proc.wait(timeout=30)
        except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
            pass
        finally:
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None


MOONCAKE_MASTER = '127.0.0.1:50051'
MOONCAKE_LIB = '/usr/local/python3.12.15/lib/python3.12/site-packages/mooncake'
MEMFABRIC_LIB = (
    '/usr/local/python3.12.15/lib/python3.12/site-packages/'
    'mooncake_transfer_engine_memfabric.libs'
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

    def __init__(self, name, model, port, prefill_port, decode_port, log_dir):
        self.name = name
        self.model = model
        self.port = port
        self.log_path = Path(log_dir) / f'{name}.log'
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


if __name__ == '__main__':
    print('这是公共模块，请通过测试用例导入使用。')
