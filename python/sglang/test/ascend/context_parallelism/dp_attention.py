"""DCP 与注意力数据并行开关对比。

DCP 与 DP attention 同开、并发大于 1 时，logprob 与关闭 DP attention 时相差小于容差。
需要 4 张卡。
"""
from server_runner import (
    Checker, PrerequisiteError, Server, assert_dcp_active, base_url, compare_runs,
    http_get, make_ids, print_plan, require_tiny_model, run_main, send_many, server_args,
)

NAME = 'dcp_dp_attention'
WORKERS = 8


def run(cfg, args, rest):
    cards = cfg.get('cards_4')
    if not cards:
        raise PrerequisiteError('配置缺少 cards_4；该用例需要 4 张卡')
    model = require_tiny_model(cfg.get('tiny_glm_dir'), 'tiny_glm_dir')
    tol = cfg.get('logprob_tol', 1e-3)
    rows = cfg.get('max_total_tokens', 4096)
    port = cfg.get('base_port', 31000)
    lengths = [5, 64, 500, 1000, 5, 64, 500, 1000]
    prompts = [make_ids(n, 3000 + n) for n in lengths]
    server_x = Server(
        f'{NAME}-X', model, port, server_args(cfg, 4, 2, rows, ['--attn-dp-size', 2]),
        cards, cfg['work_dir'],
    )
    server_y = Server(
        f'{NAME}-Y', model, port + 1, server_args(cfg, 4, 2, rows),
        cards, cfg['work_dir'],
    )

    if args.plan:
        print_plan(
            NAME, [server_x, server_y],
            f'先起 X，并发 {WORKERS} 发 {len(prompts)} 个请求并停掉，再起 Y 发同样的请求。'
            f'比较 logprob，容差 {tol}。',
        )
        return

    checker = Checker(NAME, cfg['work_dir'])
    with server_x as server:
        assert_dcp_active(checker, server, 2, rows)
        info = http_get(base_url(port) + '/server_info')
        checker.check(
            'X 的 attn_dp_size 等于 2',
            info.get('attn_dp_size') == 2,
            f'实际 {info.get("attn_dp_size")}',
        )
        runs_x = send_many(port, prompts, WORKERS)
    with server_y as server:
        assert_dcp_active(checker, server, 2, rows)
        runs_y = send_many(port + 1, prompts, WORKERS)

    max_diff, problems = compare_runs(runs_x, runs_y, tol)
    checker.check(
        f'开/关 DP attention 的 logprob 差小于 {tol}',
        not problems,
        f'最大差 {max_diff:.3e}；{problems}',
    )
    checker.finish()


run_main(NAME, run)
