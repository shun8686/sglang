"""从真实模型的 config 目录生成一个小的随机权重 checkpoint。

用法：
    python tiny_model.py --config-dir /path/to/GLM-5.3 --out /path/to/tiny-glm53

生成的目录里有 config.json（缩小后的）、分词器文件、随机权重。
两个服务加载同一份权重，输出才可比，所以不能用 --load-format dummy。
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

WEIGHT_SUFFIXES = ('.safetensors', '.bin', '.pt', '.pth', '.gguf')


def shrink(raw, num_layers, num_experts, experts_per_token, moe_intermediate):
    nested = isinstance(raw.get('text_config'), dict)
    text = raw['text_config'] if nested else raw
    first_dense = int(text.get('first_k_dense_replace') or 0)
    layers = max(num_layers, first_dense + 1)

    linear = text.get('linear_attn_config')
    if isinstance(linear, dict):
        full = list(linear.get('full_attn_layers') or [])
        if full and min(full) > layers:
            layers = min(full)
        linear['kda_layers'] = [l for l in (linear.get('kda_layers') or []) if l <= layers]
        linear['full_attn_layers'] = [l for l in full if l <= layers]

    override = {
        'num_hidden_layers': layers,
        'n_routed_experts': num_experts,
        'num_experts': num_experts,
        'num_experts_per_tok': min(experts_per_token, num_experts),
        'moe_intermediate_size': moe_intermediate,
        'quantization_config': None,
    }
    for key in ('mlp_layer_types', 'indexer_types', 'layer_types'):
        value = text.get(key)
        if isinstance(value, list):
            override[key] = value[:layers]
    if isinstance(linear, dict):
        override['linear_attn_config'] = linear

    if nested:
        raw['text_config'].update(override)
        raw['quantization_config'] = None
    else:
        raw.update(override)
    return raw, layers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-dir', required=True, help='真实模型的目录，只用它的 config 和分词器')
    parser.add_argument('--out', required=True, help='生成的小模型目录')
    parser.add_argument('--num-layers', type=int, default=4)
    parser.add_argument('--num-experts', type=int, default=8)
    parser.add_argument('--experts-per-token', type=int, default=4)
    parser.add_argument('--moe-intermediate', type=int, default=512)
    args = parser.parse_args()

    src = Path(args.config_dir)
    out = Path(args.out)
    if not (src / 'config.json').exists():
        print(f'源目录没有 config.json: {src}')
        sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)

    with open(src / 'config.json', encoding='utf-8') as f:
        raw = json.load(f)
    raw, layers = shrink(
        raw, args.num_layers, args.num_experts, args.experts_per_token, args.moe_intermediate
    )
    with open(out / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)

    for item in src.iterdir():
        if item.name == 'config.json' or item.suffix in WEIGHT_SUFFIXES:
            continue
        # Quantized-source dirs carry ModelSlim metadata (quant_model_description.json,
        # quant_model_weights.safetensors.index.json). sglang auto-detects ModelSlim
        # from quant_model_description.json and would try to load the bf16 tiny
        # checkpoint through the quant path (dtype mismatch). Drop them.
        if item.name == 'quant_model_description.json' or item.name.startswith('quant_model_weights'):
            continue
        if item.is_file():
            shutil.copy2(item, out / item.name)

    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
    except Exception as exc:
        print(f'导入 transformers 或 torch 失败: {exc}')
        sys.exit(2)
    try:
        config = AutoConfig.from_pretrained(out, trust_remote_code=True)
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        model = model.to(torch.bfloat16)
        model.save_pretrained(out)
    except Exception as exc:
        print(f'从 config 实例化模型失败: {exc}')
        print('这个架构在当前 transformers 里不能从 config 生成随机权重。')
        print('可以试 AutoModel，或换一个带预训练权重的小模型。')
        sys.exit(2)

    size = sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    print(f'生成完成: {out}（{layers} 层，{size / 1e9:.2f} GB）')


if __name__ == '__main__':
    main()
