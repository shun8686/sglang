"""DCP 下回收后重算。

小池、长输出、并发：请求被回收后重算，输出文本与单独发送时相同；
并且至少一个请求的 num_retractions 大于 0。
"""
from server_runner import (
    Checker, Server, assert_dcp_active, generate, make_ids, print_plan,
    require_tiny_model, run_main, send_many, server_args,
)

NAME = 'dcp_retraction'
WORKERS = 8
PROMPT_LEN = 256
NEW_TOKENS = 512


def run(cfg, args, rest):
    model = require_tiny_model(cfg.get('tiny_glm_dir'), 'tiny_glm_dir')
    rows = cfg.get(
        'retraction_max_total_tokens',
        cfg.get('g10_max_total_tokens', 2048),
    )
    port = cfg.get('base_port', 31000)
    server = Server(
        f'{NAME}', model, port, server_args(cfg, 2, 2, rows),
        cfg['cards'], cfg['work_dir'],
        env={'SGLANG_TEST_RETRACT': '1', 'SGLANG_TEST_RETRACT_INTERVAL': '50'},
    )
    prompts = [make_ids(PROMPT_LEN, 10000 + i) for i in range(WORKERS)]

    if args.plan:
        print_plan(
            NAME, [server],
            f'并发 {WORKERS} 发 {WORKERS} 个请求（{PROMPT_LEN} token，各生成 {NEW_TOKENS} 个）；'
            f'再逐个单独发同样的请求。期望至少一个 num_retractions 大于 0，'
            f'并发时的文本与单独发送时相同。',
        )
        return

    checker = Checker(NAME, cfg['work_dir'])
    with server as s:
        assert_dcp_active(checker, s, 2, rows)
        concurrent = send_many(port, prompts, WORKERS, NEW_TOKENS, return_logprob=True)
        solo = [generate(port, p, NEW_TOKENS, return_logprob=True) for p in prompts]

    retracted = [r['meta'].get('num_retractions') for r in concurrent]
    checker.check(
        '至少一个请求被回收过（num_retractions 大于 0）',
        any(isinstance(n, int) and n > 0 for n in retracted),
        f'实际 {retracted}',
    )
    same = [a['text'] == b['text'] for a, b in zip(concurrent, solo)]
    checker.check(
        '并发时的输出文本与单独发送时相同',
        all(same),
        f'{sum(same)}/{len(same)} 条相同',
    )
    checker.finish()


run_main(NAME, run)
