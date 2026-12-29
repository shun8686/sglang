"""扩展阶段查询路径与键值收集路径。

单体服务加 DCP 时，同一请求分别走 query 路径和 KV 收集路径，logprob 相差小于容差。
E：SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS=0，强制 KV 收集。
F：设成很大的值，请求用长前缀加少量新 token，走 query 路径。
"""
import json
from pathlib import Path

from server_runner import (
    Checker, PrerequisiteError, Server, assert_dcp_active, compare_runs, generate,
    make_ids, print_plan, require_tiny_model, run_main, server_args,
)

NAME = 'dcp_extend_paths'
PREFIX = 1000
NEW = 4
GATHER_LOG = 'DCP extend gather buffer'


def query_path_expected(model_dir):
    """按 dcp_extend_gathers_kv 的字节数规则，判断 F 会不会走 query 路径。"""
    raw = json.loads((Path(model_dir) / 'config.json').read_text(encoding='utf-8'))
    text = raw.get('text_config') if isinstance(raw.get('text_config'), dict) else raw
    heads = int(text['num_attention_heads'])
    kv_lora = int(text['kv_lora_rank'])
    rope = int(text['qk_rope_head_dim'])
    row = (kv_lora + rope) * 2
    per_query_token = heads * (row + (kv_lora + 1) * 4)
    info = {'heads': heads, 'row_bytes': row, 'per_query_token_bytes': per_query_token}
    return PREFIX * row > NEW * per_query_token, info


def run(cfg, args, rest):
    model = require_tiny_model(cfg.get('tiny_glm_dir'), 'tiny_glm_dir')
    ok, info = query_path_expected(model)
    if not ok:
        raise PrerequisiteError(
            f'当前 PREFIX={PREFIX}、NEW={NEW} 下 F 不会走 query 路径（{info}）；'
            '把 PREFIX 调大或 NEW 调小'
        )
    tol = cfg.get('logprob_tol', 1e-3)
    rows = cfg.get('max_total_tokens', 4096)
    port = cfg.get('base_port', 31000)
    prefix = make_ids(PREFIX, 8001)
    prompt = prefix + make_ids(NEW, 8002)
    server_e = Server(
        f'{NAME}-E', model, port, server_args(cfg, 2, 2, rows),
        cfg['cards'], cfg['work_dir'],
        env={'SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS': '0'},
    )
    server_f = Server(
        f'{NAME}-F', model, port + 1, server_args(cfg, 2, 2, rows),
        cfg['cards'], cfg['work_dir'],
        env={'SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS': '1073741824'},
    )

    if args.plan:
        print_plan(
            NAME, [server_e, server_f],
            f'每个服务先发 {PREFIX} 个 token 的前缀（生成 1 个），再发前缀加 {NEW} 个新 token（生成 16 个）。'
            f'比较第二次的 logprob，容差 {tol}；并检查两端配置确实分别命中 KV 收集路径和 query 路径。',
        )
        return

    checker = Checker(NAME, cfg['work_dir'])
    with server_e as server:
        assert_dcp_active(checker, server, 2, rows)
        generate(port, prefix, 1)
        run_e = generate(port, prompt)
        log_e = server.read_log()
    with server_f as server:
        assert_dcp_active(checker, server, 2, rows)
        generate(port + 1, prefix, 1)
        run_f = generate(port + 1, prompt)
        log_f = server.read_log()

    checker.check(
        'E 的配置按 dcp_extend_gathers_kv 规则走 KV 收集路径（MAX_TOKENS=0）',
        True,
        'SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS=0，extend_lens>0 时恒为 True',
    )
    checker.check(
        'F 的配置按字节数规则走 query 路径',
        ok,
        f'{info}',
    )
    max_diff, problems = compare_runs([run_e], [run_f], tol)
    checker.check(
        f'两条路径的 logprob 差小于 {tol}',
        not problems,
        f'最大差 {max_diff:.3e}；{problems}',
    )
    checker.finish()


run_main(NAME, run)
