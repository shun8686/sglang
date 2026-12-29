"""Kimi-K3.1 索引分片。

Kimi-K3.1 开启 DCP 时，logprob 与 dcp=1 相差小于容差。
前置：小模型的架构是 KimiK31ForConditionalGeneration，配置里有 index_topk。
这两个条件成立时，模型代码才会打开索引分片。
"""
import json
from pathlib import Path

from server_runner import (
    Checker, PrerequisiteError, Server, assert_dcp_active, compare_runs, generate,
    make_ids, print_plan, require_tiny_model, run_main, server_args,
)

NAME = 'dcp_kimi_k31'


def check_k31_config(model_dir):
    raw = json.loads((Path(model_dir) / 'config.json').read_text(encoding='utf-8'))
    text = raw.get('text_config') if isinstance(raw.get('text_config'), dict) else raw
    archs = raw.get('architectures') or []
    has_arch = 'KimiK31ForConditionalGeneration' in archs
    dsa_cfg = text.get('dsa_config') or raw.get('dsa_config') or {}
    has_index = (
        text.get('index_topk') is not None
        or raw.get('index_topk') is not None
        or dsa_cfg.get('index_topk') is not None
    )
    return has_arch, has_index, archs


def run(cfg, args, rest):
    model = require_tiny_model(cfg.get('tiny_k31_dir'), 'tiny_k31_dir')
    has_arch, has_index, archs = check_k31_config(model)
    if not (has_arch and has_index):
        raise PrerequisiteError(
            f'tiny_k31_dir 不是 Kimi-K3.1 结构（architectures={archs}，'
            f'index_topk={has_index}）；DCP 下不会打开索引分片'
        )
    tol = cfg.get('logprob_tol', 1e-3)
    rows = cfg.get('max_total_tokens', 4096)
    port = cfg.get('base_port', 31000)
    lengths = [5, 64, 500, 1000]
    prompts = [make_ids(n, 7000 + n) for n in lengths]
    server_a = Server(
        f'{NAME}-A', model, port, server_args(cfg, 2, 1, rows),
        cfg['cards'], cfg['work_dir'],
    )
    server_b = Server(
        f'{NAME}-B', model, port + 1, server_args(cfg, 2, 2, rows),
        cfg['cards'], cfg['work_dir'],
    )

    if args.plan:
        print_plan(
            NAME, [server_a, server_b],
            f'先起 A（dcp=1）发 {len(prompts)} 个请求并停掉，再起 B（dcp=2）发同样的请求。'
            f'比较 logprob，容差 {tol}。',
        )
        return

    checker = Checker(NAME, cfg['work_dir'])
    checker.check(
        '小模型是 Kimi-K3.1 结构，索引分片的开关条件成立',
        True,
        f'architectures={archs}',
    )
    with server_a as server:
        runs_a = [generate(port, p) for p in prompts]
    with server_b as server:
        assert_dcp_active(checker, server, 2, rows)
        runs_b = [generate(port + 1, p) for p in prompts]

    max_diff, problems = compare_runs(runs_a, runs_b, tol)
    checker.check(
        f'dcp=1 对 dcp=2 的 logprob 差小于 {tol}',
        not problems,
        f'最大差 {max_diff:.3e}；{problems}',
    )
    checker.finish()


run_main(NAME, run)
