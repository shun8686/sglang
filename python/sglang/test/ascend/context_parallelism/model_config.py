"""DCP 灰盒用例共用的伪模型 config 结构检查。"""
import json
from pathlib import Path


def check_k31_config(model_dir):
    """检查模型是否为 Kimi-K3.1 结构，且配置开启了 index_topk。"""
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


def query_path_expected(model_dir, prefix, new_tokens):
    """按 dcp_extend_gathers_kv 的字节数规则，判断 F 会不会走 query 路径。"""
    raw = json.loads((Path(model_dir) / 'config.json').read_text(encoding='utf-8'))
    text = raw.get('text_config') if isinstance(raw.get('text_config'), dict) else raw
    heads = int(text['num_attention_heads'])
    kv_lora = int(text['kv_lora_rank'])
    rope = int(text['qk_rope_head_dim'])
    row = (kv_lora + rope) * 2
    per_query_token = heads * (row + (kv_lora + 1) * 4)
    info = {'heads': heads, 'row_bytes': row, 'per_query_token_bytes': per_query_token}
    return prefix * row > new_tokens * per_query_token, info
